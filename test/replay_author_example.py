"""Replay public example at x2. Keep the released LR values and affine convention."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import nibabel as nib
import numpy as np
import torch

from compare_hcp_encoders import ROOT, UPSTREAM, predict, digest

OUT = ROOT/'data/runs/hcp_pair_v1/replay'
EXAMPLE = ROOT/'data/raw/ArSSR_example'


def compare(img,reference):
    pred = img.get_fdata(dtype=np.float32)
    ref = reference.get_fdata(dtype=np.float32)
    assert pred.shape==ref.shape and np.isfinite(pred).all()
    err = abs(pred-ref)
    roi = err[ref.shape[0]//2,ref.shape[1]//2-36:ref.shape[1]//2+36,ref.shape[2]//2-36:ref.shape[2]//2+36]
    return dict(mae=float(err.mean()),max_abs=float(err.max()),central_roi_mae=float(roi.mean()),
                range=[float(pred.min()),float(pred.max())],affine_match=bool(np.allclose(img.affine,reference.affine,atol=1e-5)),
                orientation=nib.aff2axcodes(img.affine),shape=pred.shape)


def main():
    OUT.mkdir(exist_ok=True)
    raw = nib.load(EXAMPLE/'LR/LR.nii.gz')
    ref = nib.load(EXAMPLE/'SR/SR.nii.gz')
    assert tuple(2*n for n in raw.shape)==ref.shape
    x = torch.from_numpy(raw.get_fdata(dtype=np.float32).T.copy())[None,None]
    affine = raw.affine @ np.diag([.5,.5,.5,1.])
    scores = {}
    for name in ('RDN','ResCNN'):
        print('Checking published reference with',name,flush=True)
        p = OUT/(name+'.nii.gz')
        if not p.exists():
            pred = predict(x,ref.shape[::-1],name)
            nib.save(nib.Nifti1Image(pred.T,affine),p)
        scores[name] = compare(nib.load(p),ref)
        (OUT/'candidates.json').write_text(json.dumps(scores,indent=2))
        print(name,scores[name],flush=True)
    name = min(scores,key=lambda k:scores[k]['mae'])
    # Filename does not identify a checkpoint. Numerical match is evidence only.
    cli = OUT/'cli'
    cli.mkdir(exist_ok=True)
    device = 'cpu'
    status = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    for gpu,free,util in csv.reader(status.splitlines(),skipinitialspace=True):
        if int(free)>23000 and int(util)<5:
            os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
            device = gpu
            break
    print('Running unmodified author test.py:',name,device,flush=True)
    subprocess.run([sys.executable,str(UPSTREAM/'test.py'),'-input_path',str(EXAMPLE/'LR'),
                    '-output_path',str(cli),'-pre_trained_model',str(ROOT/f'data/weights/ArSSR/ArSSR_{name}.pkl'),
                    '-encoder',name,'-scale','2','-is_gpu',str(int(device!='cpu')),'-gpu',device if device!='cpu' else '0'],check=True)
    actual, = cli.glob('*.nii.gz')
    upstream = nib.load(actual)
    report = dict(candidate=name,weights_sha256={k:digest(ROOT/f'data/weights/ArSSR/ArSSR_{k}.pkl') for k in scores},
                  reference_sha256=digest(EXAMPLE/'SR/SR.nii.gz'),input_sha256=digest(EXAMPLE/'LR/LR.nii.gz'),
                  cli_vs_published=compare(upstream,ref),cached_vs_cli=compare(nib.load(OUT/(name+'.nii.gz')),upstream))
    (OUT/'replay.json').write_text(json.dumps(report,indent=2))
    print('Completed replay',report,flush=True)


if __name__=='__main__':
    main()
