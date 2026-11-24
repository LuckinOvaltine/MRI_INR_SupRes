"""Formal three-scale D1 experiment. Run with the same environment as formal E1."""
import argparse
import csv
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage

from formal_e1 import atomic_save
from pilot_sr import ROOT, UPSTREAM, digest, infer
from short_e1 import F, pair
from update_guard import UpdateGuard

SCALES = (1.5, 2, 3)
OUT = ROOT / 'data/runs/e2_formal_v1'
E1 = ROOT / 'data/runs/e1_formal_v1/arssr'


def reduce_axis(array, axis, scale):
    x = np.moveaxis(array, axis, -1)
    blocks = x.reshape(*x.shape[:-1], -1, 3)
    if scale == 3:
        low = blocks.mean(axis=-1)
    else:
        # Two equal-width cells per three HR voxels, exact overlap weights.
        a, b, c = np.moveaxis(blocks, -1, 0)
        low = np.stack(((2*a+b)/3, (b+2*c)/3), -1).reshape(*x.shape[:-1], -1)
    return np.moveaxis(low, -1, axis)


def arrays(row, scale):
    path = row['path_relative_to_data']
    if scale == 2:
        return pair(path)
    raw = nib.load(ROOT/'data'/path).get_fdata(dtype=np.float32)
    ref = raw[tuple(slice(0, n-n%3) for n in raw.shape)]
    low = ndimage.gaussian_filter(ref, 0.4*scale, mode='reflect')
    for axis in range(3):
        low = reduce_axis(low, axis, scale)
    lo, hi = low.min(), low.max()
    assert hi > lo and np.isfinite(ref).all()
    return ((low-lo)/(hi-lo)).T, ((ref-lo)/(hi-lo)).T


def check_grid(row):
    img = nib.load(ROOT/'data'/row['path_relative_to_data'])
    report = []
    for scale in SCALES:
        low, ref = arrays(row, scale)
        hr = np.array(ref.T.shape)
        lr = np.array(low.T.shape)
        np.testing.assert_equal(lr*scale, hr)
        transform = np.diag([scale, scale, scale, 1.])
        transform[:3, 3] = (scale-1)/2
        affine = img.affine @ transform
        for x in (np.zeros(3)-0.5, lr-0.5, lr//2):
            np.testing.assert_allclose(nib.affines.apply_affine(affine, x),
                nib.affines.apply_affine(img.affine, (x+.5)*scale-.5), atol=1e-5)
        report.append(dict(scale=scale, hr=hr.tolist(), lr=lr.tolist(), lr_affine=affine.tolist()))
    np.testing.assert_allclose(reduce_axis(np.arange(6.), 0, 1.5), [1/3,5/3,10/3,14/3])
    return report


def train_subject(net, opt, guard, row, scale, rng):
    lr, ref = arrays(row, scale)
    threshold = .1*np.percentile(lr[lr>0], 99)
    stride = 2 if scale == 1.5 else 1
    width = int(16*scale)
    for j in range(8):
        for _ in range(64):
            pos = [stride*int(rng.integers((n-16)//stride+1)) for n in lr.shape]
            patch = lr[tuple(slice(s,s+16) for s in pos)]
            if j%4 == 0 or (patch>threshold).mean() >= .25:
                break
        target = ref[tuple(slice(int(s*scale), int(s*scale)+width) for s in pos)]
        ids = rng.choice(width**3, 2048, replace=False)
        idx = np.array(np.unravel_index(ids, target.shape)).T
        coords = torch.from_numpy((2*(idx+.5)/width-1).astype('float32')).cuda()[None]
        pred = net(torch.from_numpy(patch.copy()).cuda()[None,None], coords).flatten()
        loss = F.l1_loss(pred, torch.from_numpy(target[tuple(idx.T)]).cuda())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), float('inf'), error_if_nonfinite=True)
        guard.step(opt)


def gallery(subject, scale, interp, pred, ref):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    mid = ref.shape[0]//2
    fig, axes = plt.subplots(3,3, figsize=(8,7), constrained_layout=True)
    h,w = ref.shape[1:]
    roi = np.s_[h//5:h//5+72, w//2-36:w//2+36]
    truth = ref[mid,::-1][roi]
    for col,(name,vol) in enumerate(zip(('Trilinear','ArSSR','Reference'),(interp,pred,ref))):
        plane = vol[mid,::-1]
        for ax in axes[:,col]:
            ax.axis('off')
        axes[0,col].set_title(name)
        axes[0,col].imshow(plane, cmap='gray', vmin=0, vmax=1)
        axes[0,col].add_patch(plt.Rectangle((w//2-36,h//5),72,72,fill=False,color='cyan'))
        axes[1,col].imshow(plane[roi], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
        if col < 2:
            axes[2,col].imshow(abs(plane[roi]-truth), cmap='inferno', vmin=0, vmax=.15)
    fig.suptitle(f'{subject} | D1 x{scale} | ROI absolute error 0 to 0.15')
    fig.savefig(OUT/f'{subject}_x{scale}.png',dpi=120)
    plt.close(fig)


@torch.inference_mode()
def evaluate(val, weights, render=False):
    rows = []
    for row in val:
        for scale in SCALES:
            lr, ref = arrays(row, scale)
            x = torch.from_numpy(lr.copy()).cuda()[None,None]
            pred = infer(x, ref.shape, 32768, weights)
            base = F.interpolate(x,size=ref.shape,mode='trilinear',align_corners=False)[0,0].cpu().numpy()
            labels,_ = ndimage.label(ref > .1*np.percentile(ref[ref>0],99))
            mask = ndimage.binary_fill_holes(labels == 1+np.bincount(labels.ravel())[1:].argmax())
            for name,vol in [('arssr',pred),('trilinear',base)]:
                err = np.abs(vol-ref)
                assert np.isfinite(err).all()
                rows.append(dict(subject=row['subject'],site=row['site'],scale=scale,method=name,
                                 full=float(err.mean()),foreground=float(err[mask].mean()),
                                 psnr=float(-10*np.log10(np.mean(err**2)))))
            if render and row['subject'] in ('IXI484','IXI491'):
                gallery(row['subject'], scale, base, pred, ref)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    prior = json.loads((E1/'plan.json').read_text())
    split = ROOT/'data/processed/IXI/split_v1.csv'
    assert digest(split) == prior['split']
    train, val = prior['train'], prior['val']
    with split.open() as f:
        frozen = list(csv.DictReader(f))
    assert len(train)==96 and len(val)==9
    assert all(r in frozen and r['split']==role for role,rows in [('train',train),('val',val)] for r in rows)
    sys.path.insert(0,str(UPSTREAM))
    from model import ArSSR
    plan = dict(e1_plan=digest(E1/'plan.json'),train=train,val=val,split=prior['split'],scales=SCALES,
                epochs=6,patches=8,seed=42,lr=.0001,queries=2048,patch_width_lr=16,decoder_bias=.1,
                training='from scratch, rotate scale by subject within site each epoch',
                selection='minimum mean foreground MAE across subjects and scales, earliest tie',
                geometry=check_grid(val[0]),geometry_subject=val[0]['subject'],
                degradation='reflect Gaussian sigma=0.4*scale then cell-overlap average, crop high edge, LR minmax',
                code={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__).resolve(),ROOT/'scripts/pilot_sr.py',
                      ROOT/'scripts/short_e1.py',ROOT/'scripts/formal_e1.py',ROOT/'scripts/update_guard.py',
                      *sorted(UPSTREAM.glob('*.py'))]},torch=str(torch.__version__),cuda=torch.version.cuda)
    manifest = OUT/'plan.json'
    if manifest.exists():
        if not args.resume or json.loads(manifest.read_text()) != json.loads(json.dumps(plan)):
            raise RuntimeError('Existing run or changed protocol')
    else:
        manifest.write_text(json.dumps(plan,indent=2))
    torch.manual_seed(42)
    net = ArSSR('ResCNN',128,4,256).cuda()
    with torch.no_grad():
        net.decoder.stage_two[-2].bias.fill_(.1)
    opt = torch.optim.Adam(net.parameters(),lr=.0001)
    guard = UpdateGuard()
    history = []
    latest = OUT/'latest.pt'
    if args.resume and latest.exists():
        state = torch.load(latest,map_location='cpu',weights_only=True)
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        history = state['history']
        guard.streak = state['streak']
    weights = OUT/'evaluation_weights.pt'
    for epoch in range(len(history),6):
        rng = np.random.default_rng(4300+epoch)
        net.train()
        for i in rng.permutation(len(train)):
            train_subject(net,opt,guard,train[i],SCALES[(int(i)+epoch)%3],rng)
        net.eval()
        atomic_save(net.state_dict(), weights)
        rows = evaluate(val,weights)
        score = float(np.mean([r['foreground'] for r in rows if r['method']=='arssr']))
        best = all(score < old['score'] for old in history)
        history.append(dict(epoch=epoch+1,score=score,rows=rows))
        if best:
            atomic_save(net.state_dict(), OUT/'best.pt')
        atomic_save(dict(model=net.state_dict(),optimizer=opt.state_dict(),history=history,
                         streak=guard.streak),latest)
        (OUT/'validation.json').write_text(json.dumps(history,indent=2))
        print(f'Epoch {epoch+1}/6 foreground MAE {score:.6f}',flush=True)
    best = min(history,key=lambda h:h['score'])
    rows = evaluate(val,OUT/'best.pt',render=True)
    for actual,expected in zip(rows,best['rows']):
        assert (actual['subject'],actual['method'],actual['scale']) == (expected['subject'],expected['method'],expected['scale'])
        np.testing.assert_allclose([actual[k] for k in ('full','foreground','psnr')],
                                   [expected[k] for k in ('full','foreground','psnr')],rtol=1e-5)
    with (OUT/'paired.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Completed validation: best epoch {best['epoch']}, {len(rows)} records",flush=True)


if __name__ == '__main__':
    main()
