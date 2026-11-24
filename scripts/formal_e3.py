"""Matched x2 D1/D2 validation; train only the whole-volume Fourier D2 arm."""
import argparse
import csv
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy import fft, ndimage

from formal_e1 import atomic_save
from pilot_sr import digest, ROOT, UPSTREAM, infer
from short_e1 import F, pair, sample, predictions
from update_guard import UpdateGuard

OUT = ROOT/'data/runs/e3_formal_v1'
E1 = ROOT/'data/runs/e1_formal_v1/arssr'


def fourier_low(ref):
    # Rectangular passband, omit LR Nyquist, evaluate retained modes at 2*j+0.5.
    arr = ref
    for axis,n in enumerate(ref.shape):
        freq = fft.rfftfreq(n)
        kernel = ((freq < .25) * np.exp(1j*np.pi*freq)).astype(np.complex64)
        shape = [1]*ref.ndim
        shape[axis] = len(freq)
        spec = fft.rfft(arr,axis=axis)
        spec *= kernel.reshape(shape)
        arr = np.take(fft.irfft(spec,n=n,axis=axis),np.arange(0,n,2),axis=axis)
    return arr


def d2_pair(path):
    raw = nib.load(ROOT/'data'/path).get_fdata(dtype=np.float32)
    ref = raw[tuple(slice(0,n-n%2) for n in raw.shape)]
    lr = fourier_low(ref)
    lo,hi = lr.min(),lr.max()
    assert np.isfinite(ref).all() and hi>lo and tuple(2*n for n in lr.shape)==ref.shape
    return ((lr-lo)/(hi-lo)).T, ((ref-lo)/(hi-lo)).T


def train_epoch(net,opt,guard,rows,epoch):
    rng = np.random.default_rng(4300+epoch)
    loc = np.random.default_rng(4400+epoch)
    net.train()
    for i in rng.permutation(len(rows)):
        arrays = d2_pair(rows[i]['path_relative_to_data'])
        # Match E1 patch positions and query IDs exactly across the two training arms.
        lr,_ = pair(rows[i]['path_relative_to_data'])
        threshold = .1*np.percentile(lr[lr>0],99)
        for j in range(8):
            for _ in range(64):
                pos = [int(loc.integers(0,n-15)) for n in lr.shape]
                if j%4==0 or (lr[tuple(slice(s,s+16) for s in pos)]>threshold).mean()>=.25:
                    break
            batch = sample(arrays,rng,pos)
            opt.zero_grad()
            F.l1_loss(predictions(net,'arssr',batch),batch[-1]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),float('inf'),error_if_nonfinite=True)
            guard.step(opt)


def measure(ref,pred,mask):
    err = np.abs(ref-pred)
    assert np.isfinite(err).all()
    return dict(full=float(err.mean()),foreground=float(err[mask].mean()),
                psnr=float(-10*np.log10(np.mean(err**2))))


def plot(subject,domain,volumes):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(2,4,figsize=(11,5),constrained_layout=True)
    for col,(label,v) in enumerate(volumes.items()):
        plane = v[v.shape[0]//2,::-1]
        h,w = plane.shape
        roi = plane[h//5:h//5+72,w//2-36:w//2+36]
        for ax,img in zip(axes[:,col],(plane,roi)):
            ax.imshow(img,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
            ax.axis('off')
        axes[0,col].set_title(label)
    fig.suptitle(f'{subject} | {domain} x2 | common D1 intensity window')
    fig.savefig(OUT/f'{subject}_{domain}.png',dpi=120)
    plt.close(fig)


@torch.inference_mode()
def evaluate(rows, weights, final=False):
    results = []
    for row in rows:
        path = row['path_relative_to_data']
        d1,common = pair(path)
        labels,_ = ndimage.label(common>.1*np.percentile(common[common>0],99))
        mask = ndimage.binary_fill_holes(labels==1+np.bincount(labels.ravel())[1:].argmax())
        for domain in (('D1','D2') if final else ('D2',)):
            lr,ref = (d1,common) if domain=='D1' else d2_pair(path)
            # Undo domain-specific LR min-max units using the two affine-related HR references.
            gain = float(np.ptp(common)/np.ptp(ref))
            offset = float(common.min()-gain*ref.min())
            np.testing.assert_allclose(gain*ref+offset,common,atol=2e-6)
            x = torch.from_numpy(lr.copy()).cuda()[None,None]
            volumes = {}
            if final:
                volumes['Trilinear'] = F.interpolate(x,scale_factor=2,mode='trilinear',align_corners=False)[0,0].cpu().numpy()
            for name,weight in weights.items():
                volumes[name] = infer(x,ref.shape,32768,weight)
            for name,pred in volumes.items():
                volumes[name] = gain*pred+offset
                results.append(dict(subject=row['subject'],site=row['site'],domain=domain,method=name,
                                    **measure(common,volumes[name],mask)))
            if final and row['subject'] in ('IXI484','IXI491'):
                plot(row['subject'],domain,dict(**volumes,Reference=common))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    prior = json.loads((E1/'plan.json').read_text())
    assert digest(ROOT/'data/processed/IXI/split_v1.csv')==prior['split']
    assert all(r['split']=='train' for r in prior['train']) and all(r['split']=='val' for r in prior['val'])
    for file,sha in prior['source'].items():
        assert digest(ROOT/'scripts'/file)==sha
    # Verify offset, DC gain and suppression above the passband on a periodic signal.
    i = np.arange(32)
    wave = 2+np.cos(2*np.pi*i/16)+np.cos(2*np.pi*12*i/32)
    np.testing.assert_allclose(fourier_low(wave),2+np.cos(2*np.pi*(2*np.arange(16)+.5)/16),atol=1e-6)
    plan = dict(e1_plan=digest(E1/'plan.json'),e1_best=digest(E1/'best.pt'),source=digest(Path(__file__)),
                split=prior['split'],torch=str(torch.__version__),cuda=torch.version.cuda,
                train=prior['train'],val=prior['val'],seed=42,epochs=6,patches=8,queries=2048,
                selection='minimum mean D2 validation foreground MAE in common D1 intensity units, earliest tie',
                degradation='whole-volume real Fourier rectangular passband abs(f)<0.25 cycles/HR voxel, periodic, centers 2j+0.5, no noise, LR minmax without clipping',
                mask='fixed E1 D1 reference mask; D1 and D2 outputs evaluated in E1 units')
    manifest = OUT/'plan.json'
    if manifest.exists():
        if not args.resume or plan!=json.loads(manifest.read_text()):
            raise RuntimeError('Existing run or changed protocol')
    else:
        manifest.write_text(json.dumps(plan,indent=2))
    sys.path.insert(0,str(UPSTREAM))
    from model import ArSSR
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
    for epoch in range(len(history),6):
        train_epoch(net,opt,guard,prior['train'],epoch)
        atomic_save(net.state_dict(),OUT/'evaluation.pt')
        rows = evaluate(prior['val'],{'D2-trained':OUT/'evaluation.pt'})
        score = float(np.mean([r['foreground'] for r in rows]))
        if all(score<h['score'] for h in history):
            atomic_save(net.state_dict(),OUT/'best.pt')
        history.append(dict(epoch=epoch+1,score=score,rows=rows))
        atomic_save(dict(model=net.state_dict(),optimizer=opt.state_dict(),history=history,streak=guard.streak),latest)
        (OUT/'validation.json').write_text(json.dumps(history,indent=2))
        print(f'Epoch {epoch+1}/6 foreground MAE {score:.6f}',flush=True)
    atomic_save(torch.load(E1/'best.pt',map_location='cpu',weights_only=True)['model'],OUT/'frozen_d1.pt')
    rows = evaluate(prior['val'],{'D1-trained':OUT/'frozen_d1.pt','D2-trained':OUT/'best.pt'},True)
    with (E1.parent/'review/paired.csv').open() as f:
        e1 = {(r['subject'],r['method']):r for r in csv.DictReader(f)}
    best = min(history,key=lambda h:h['score'])
    d2 = {r['subject']:r for r in best['rows']}
    for r in rows:
        if r['domain']=='D1' and r['method'] in ('Trilinear','D1-trained'):
            ref = e1[r['subject'],'interp' if r['method']=='Trilinear' else 'arssr']
        elif r['domain']=='D2' and r['method']=='D2-trained':
            ref = d2[r['subject']]
        else:
            continue
        for key in ('full','foreground','psnr'):
            np.testing.assert_allclose(r[key],float(ref[key]),rtol=1e-5,atol=1e-7)
    with (OUT/'paired.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Completed validation: best epoch {best['epoch']}, {len(rows)} records",flush=True)


if __name__=='__main__':
    main()
