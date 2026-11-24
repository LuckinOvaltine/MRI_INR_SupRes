"""Matched public HCP checkpoints on fixed IXI validation subjects, D1 only."""
import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from formal_e2 import arrays
from pilot_sr import ROOT, UPSTREAM, digest
from short_e1 import F
from heldout_ixi import ssim
sys.path.insert(0,str(UPSTREAM))
from model import ArSSR

OUT = ROOT/'data/runs/hcp_pair_v1'


@torch.inference_mode()
def predict(x,shape,name):
    path = ROOT/f'data/weights/ArSSR/ArSSR_{name}.pkl'
    model = ArSSR(name,128,4,256).to(x.device).eval()
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    probe = torch.tensor([[[-.47,.31,.77],[0.,0.,0.]]],device=x.device)
    features = model.encoder(x)
    # Same published decoder; avoid re-encoding for each query chunk.
    expected = model(x,probe)
    model.encoder = torch.nn.Identity()
    torch.testing.assert_close(model(features,probe),expected)
    output = np.empty(np.prod(shape),np.float32)
    dims = torch.tensor(shape,device=x.device)
    for start in range(0,output.size,32768):
        ids = torch.arange(start,min(start+32768,output.size),device=x.device)
        idx = torch.stack((ids//(shape[1]*shape[2]),ids//shape[2]%shape[1],ids%shape[2]),-1)
        coords = (2*(idx.float()+.5)/dims-1)[None]
        output[start:start+len(ids)] = model(features,coords).flatten().cpu().numpy()
    return output.reshape(shape)


def main(device):
    prior = json.loads((ROOT/'data/runs/e2_formal_v1/plan.json').read_text())
    cases = [('IXI484',2),('IXI491',2),('IXI491',3)]
    order = np.random.default_rng(20261122)
    key = {}
    scores = []
    for subject,scale in cases:
        row, = [r for r in prior['val'] if r['subject']==subject and r['split']=='val']
        lr,ref = arrays(row,scale)
        x = torch.from_numpy(lr.copy()).to(device)[None,None]
        volumes = {'Reference':ref,'Trilinear':F.interpolate(x,size=ref.shape,mode='trilinear',align_corners=False)[0,0].cpu().numpy()}
        labels,_ = ndimage.label(ref>.1*np.percentile(ref[ref>0],99))
        mask = ndimage.binary_fill_holes(labels==1+np.bincount(labels.ravel())[1:].argmax())
        case = f'{subject}_x{scale}'
        key[case] = dict(zip(('A','B'),order.permutation(['RDN','ResCNN']).tolist()))
        for label,name in key[case].items():
            print('Running',case,label,flush=True)
            volumes[label] = predict(x,ref.shape,name)
        fig,axes = plt.subplots(3,4,figsize=(12,8),constrained_layout=True)
        for col,(label,vol) in enumerate(volumes.items()):
            p = vol[len(ref)//2,::-1]
            h,w = p.shape
            roi = np.s_[h//5:h//5+72,w//2-36:w//2+36]
            error = vol-ref
            if label!='Reference':
                scores.append(dict(case=case,label=label,encoder=key[case].get(label,label),
                    foreground=float(abs(error[mask]).mean()),full=float(abs(error).mean()),
                    psnr=float(-10*np.log10((error**2).mean())),ssim=ssim(vol,ref)))
            for ax,img in zip(axes[:,col],(p,p[roi],error[len(ref)//2,::-1][roi])):
                ax.axis('off')
                signed = ax==axes[2,col]
                ax.imshow(img,cmap='RdBu_r' if signed else 'gray',vmin=-.12 if signed else 0,
                          vmax=.12 if signed else 1,interpolation='nearest')
            axes[0,col].set_title(label)
            axes[0,col].add_patch(plt.Rectangle((w//2-36,h//5),72,72,fill=False,color='cyan'))
        fig.suptitle(f'{case} | D1 | signed error: prediction minus reference')
        fig.savefig(OUT/(case+'.png'),dpi=120)
        plt.close(fig)
        (OUT/'results.json').write_text(json.dumps(scores,indent=2))
        print('Completed',case,flush=True)
    (OUT/'key.json').write_text(json.dumps(key,indent=2))
    print('Finished all pairs',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',default='cpu')
    main(parser.parse_args().device)
