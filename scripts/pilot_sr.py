"""IXI T1 whole-volume x2 pilot; run metadata and outputs stay under data/runs."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import sys
import time

import nibabel as nib
import numpy as np
import scipy
from scipy.ndimage import gaussian_filter
import torch
import torch.nn.functional as functional

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / 'third_party/ArSSR'
REVISION = '7e10fe0117efda7091d7ecda45c34a7202439642'
WEIGHTS = ROOT / 'data/weights/ArSSR/ArSSR_ResCNN.pkl'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_volume(path, array, affine, units):
    image = nib.Nifti1Image(np.asarray(array, dtype=np.float32), affine)
    image.header.set_xyzt_units(*units)
    nib.save(image, path)
    saved = nib.load(path)
    if saved.shape != array.shape or not np.allclose(saved.affine, affine, atol=1e-4, rtol=0):
        raise ValueError(f'Grid changed on export: {path.name}')


def infer(lr, shape, chunk, weights=WEIGHTS):
    sys.path.insert(0, str(UPSTREAM))
    from model import ArSSR
    network = ArSSR('ResCNN', 128, 4, 256).cuda().eval()
    network.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
    dims = torch.tensor(shape, device='cuda')
    output = np.empty(np.prod(shape), np.float32)
    with torch.inference_mode():
        features = network.encoder(lr)
        for start in range(0, output.size, chunk):
            flat = torch.arange(start, min(start + chunk, output.size), device='cuda')
            indices = torch.stack((flat // (shape[1]*shape[2]), (flat // shape[2]) % shape[1], flat % shape[2]), -1)
            coords = (2 * (indices.float() + 0.5) / dims - 1).unsqueeze(0)
            samples = functional.grid_sample(features, coords.flip(-1)[:, None, None], mode='bilinear', align_corners=False)
            inputs = torch.cat((samples[0, :, 0, 0].T, coords[0]), -1)
            predicted = network.decoder(inputs).reshape(-1)
            if start == 0:
                probe = torch.linspace(0, len(flat)-1, 19, device='cuda').long()
                direct = network(lr, coords[:, probe]).flatten()
                torch.testing.assert_close(predicted[probe], direct, rtol=1e-4, atol=2e-5)
            output[start:start+len(flat)] = predicted.cpu().numpy()
    return output.reshape(shape)


def preview(run, arrays, affine):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 3, figsize=(9, 9), constrained_layout=True)
    for col, (title, array) in enumerate(arrays):
        canonical = nib.as_closest_canonical(nib.Nifti1Image(array, affine))
        ras = np.asarray(canonical.dataobj)
        spacing = nib.affines.voxel_sizes(canonical.affine)
        for axis, plane in enumerate(('Sagittal', 'Coronal', 'Axial')):
            remaining = [idx for idx in range(3) if idx != axis]
            axes[axis, col].imshow(np.take(ras, ras.shape[axis]//2, axis=axis).T, origin='lower',
                                   cmap='gray', vmin=0, vmax=1, aspect=spacing[remaining[1]]/spacing[remaining[0]])
            axes[axis, col].set_title(f'{title} | {plane}')
            axes[axis, col].axis('off')
    fig.savefig(run / 'preview.png', dpi=125)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', required=True)
    parser.add_argument('--chunk', type=int, default=32768)
    args = parser.parse_args()
    if not re.fullmatch(r'IXI\d+-[A-Za-z]+-\d+-T1\.nii\.gz', args.case) or args.chunk < 1:
        parser.error('Expected an IXI T1 filename and a positive query chunk size.')
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 12 * 1024**3:
        raise RuntimeError('Select an available GPU with at least 12 GiB free for this pilot.')
    if digest(WEIGHTS) != '640efd5f7345d82b7bce29d772a0c976b0c8a642966fdc7c5b52eb9a9e4beecb':
        raise RuntimeError('Unexpected ResCNN checkpoint hash')
    started = time.monotonic()
    source = ROOT / 'data/raw/IXI/T1' / args.case
    image = nib.load(source)
    raw = image.get_fdata(dtype=np.float32)
    if raw.ndim != 3 or not np.isfinite(raw).all():
        raise ValueError('Expected one finite 3D volume')
    ref = raw[tuple(slice(0, size - size%2) for size in raw.shape)]
    shape = tuple(reversed(ref.shape))
    blurred = gaussian_filter(ref, sigma=0.8, mode='reflect')
    lr = blurred.reshape(ref.shape[0]//2, 2, ref.shape[1]//2, 2, ref.shape[2]//2, 2).mean(axis=(1,3,5))
    low, high = float(lr.min()), float(lr.max())
    if high <= low:
        raise ValueError('LR volume has no intensity variation')
    lr = (lr-low)/(high-low)
    ref = (ref-low)/(high-low)
    transform = np.diag([2.,2.,2.,1.]); transform[:3,3] = 0.5
    lr_affine = image.affine @ transform
    lr_tensor = torch.from_numpy(np.ascontiguousarray(lr.T))[None,None].cuda()
    baseline = functional.interpolate(lr_tensor, size=shape, mode='trilinear', align_corners=False)[0,0].cpu().numpy().T
    sr = infer(lr_tensor, shape, args.chunk).T
    if not np.isfinite(sr).all():
        raise ValueError('Nonfinite ArSSR result')
    identifier = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_' + args.case.split('-')[0] + '_x2'
    run = ROOT / 'data/runs' / identifier
    run.mkdir(exist_ok=False)
    units = image.header.get_xyzt_units()
    for name, array, affine in [('reference',ref,image.affine),('lr',lr,lr_affine),('trilinear',baseline,image.affine),('arssr',sr,image.affine)]:
        save_volume(run / (name+'.nii.gz'), array, affine, units)
    preview(run, [('Reference',ref),('Trilinear x2',baseline),('ArSSR x2',sr)], image.affine)
    info = dict(run_id=identifier, status='pretrained_inference_only', source=str(source.relative_to(ROOT)),
                source_url='https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-T1.tar',
                source_sha256=digest(source), source_shape=raw.shape, reference_shape=ref.shape, lr_shape=lr.shape,
                spacing=image.header.get_zooms()[:3], affine=image.affine.tolist(), lr_affine=lr_affine.tolist(),
                degradation='Trim last odd voxel; Gaussian sigma 0.8 in reference voxels (reflect); nonoverlapping 2x2x2 mean',
                normalization={'LR_min':low,'LR_max':high,'clip':False}, query_chunk=args.chunk,
                geometry='NIfTI ijk reversed to network kji; cell-center coordinates; align_corners=False',
                checkpoint_sha256=digest(WEIGHTS), upstream=REVISION, script_sha256=digest(Path(__file__)),
                gpu=torch.cuda.get_device_name(0), gpu_selection=os.getenv('CUDA_VISIBLE_DEVICES'),
                peak_allocated_MiB=round(torch.cuda.max_memory_allocated()/2**20), python=platform.python_version(),
                torch=torch.__version__, cuda=torch.version.cuda, numpy=np.__version__, scipy=scipy.__version__, nibabel=nib.__version__,
                full_volume_MAE={name:float(np.abs(arr-ref).mean()) for name,arr in [('trilinear',baseline),('arssr',sr)]},
                elapsed_seconds=round(time.monotonic()-started,1))
    info['spacing'] = [float(value) for value in info['spacing']]
    (run/'run.json').write_text(json.dumps(info, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(info))


if __name__ == '__main__':
    main()
