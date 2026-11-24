"""Matched Cubic x2 training and D1/Cubic crossover on the frozen E1 cohort."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy import ndimage
import torch

from formal_e1 import atomic_save
from heldout_ixi import read, save, ssim
from pilot_sr import ROOT, UPSTREAM, digest, infer
from short_e1 import F, pair, predictions, sample
from update_guard import UpdateGuard

RUNS = ROOT / 'data/runs'
OUT = RUNS / 'cubic_x2_matched_v1'
E1 = RUNS / 'e1_formal_v1/arssr'
SCREEN = RUNS / 'rdn_cubic_val9_v1'
sys.path.insert(0, str(UPSTREAM))
from model import ArSSR


def inputs(row):
    d1, ref = pair(row['path_relative_to_data'])
    ref = np.ascontiguousarray(ref)
    cubic = ndimage.zoom(ref, .5, order=3, grid_mode=True, mode='reflect')
    assert cubic.shape == d1.shape and np.isfinite(cubic).all()
    return d1, cubic, ref


def foreground(ref):
    labels, _ = ndimage.label(ref > .1 * np.percentile(ref[ref > 0], 99))
    return ndimage.binary_fill_holes(labels == 1 + np.bincount(labels.ravel())[1:].argmax())


def plane_roi(v):
    plane = v[len(v)//2, ::-1]
    h, w = plane.shape
    return plane, plane[h//5:h//5+72, w//2-36:w//2+36]


def metrics(v, ref, mask):
    err = v - ref
    result = dict(foreground=float(np.abs(err[mask]).mean()), full=float(np.abs(err).mean()),
                  roi=float(np.abs(plane_roi(err)[1]).mean()),
                  psnr=float(-10*np.log10(np.mean(err**2))), ssim=float(ssim(v, ref)))
    assert np.isfinite(list(result.values())).all()
    return result


def check_scores(current, archived, keys):
    for k in keys:
        np.testing.assert_allclose(current[k], float(archived[k]), atol=3e-7, rtol=1e-5,
                                   err_msg=k)


def preflight():
    prior = json.loads((E1/'plan.json').read_text())
    screen = json.loads((SCREEN/'plan.json').read_text())
    split = ROOT/'data/processed/IXI/split_v1.csv'
    assert digest(split) == prior['split']
    rows = read(split)
    for group, length in [('train', 96), ('val', 9)]:
        cohort = prior[group]
        assert len({r['subject'] for r in cohort}) == len(cohort) == length
        assert all(r['split'] == group and r in rows for r in cohort)
    assert prior['val'] == screen['val']
    assert (prior['seed'], prior['epochs'], prior['patches']) == (42, 6, 8)
    assert prior['torch'] == str(torch.__version__) and prior['cuda'] == torch.version.cuda
    for name, sha in prior['source'].items():
        assert digest(ROOT/'scripts'/name) == sha
    assert (SCREEN/'exit.code').read_text().strip() == '0'
    sources = [Path(__file__), ROOT/'scripts/heldout_ixi.py',
               *(UPSTREAM/n for n in ('model.py','encoder.py','decoder.py'))]
    plan = dict(e1_plan=digest(E1/'plan.json'), e1_checkpoint=digest(E1/'best.pt'),
                screen_plan=digest(SCREEN/'plan.json'), screen_scores=digest(SCREEN/'scores.csv'),
                e1_scores=digest(E1.parent/'review/paired.csv'), split=prior['split'],
                source={p.name:digest(p) for p in sources}, torch=str(torch.__version__),
                scipy=scipy.__version__, numpy=np.__version__, cuda=torch.version.cuda,
                train=prior['train'], val=prior['val'], epochs=6, patches=8, queries=2048, seed=42,
                model='ArSSR ResCNN 128/4/256 from scratch, final bias 0.1, Adam lr=1e-4, L1',
                operator='normalized E1 HR -> scipy cubic zoom 0.5, grid_mode=True, reflect, prefilter=True; no clipping',
                sampling='E1 D1 foreground acceptance, permutation/queries 4300+epoch, positions 4400+epoch',
                selection='minimum mean subject Cubic validation foreground MAE; earliest tie',
                analysis='two inputs x two checkpoints and trilinear; same mask, unit PSNR/SSIM range and 72x72 ROI as frozen screen; prior HCP RDN scores reused')
    manifest = OUT/'plan.json'
    if manifest.exists():
        assert json.loads(manifest.read_text()) == plan, 'Run protocol changed'
    else:
        save(manifest, plan)
    row, = [r for r in prior['val'] if r['subject'] == 'IXI307']
    assert digest(ROOT/'data'/row['path_relative_to_data']) == screen['input_hash'][row['subject']]
    d1, cubic, ref = inputs(row)
    mask = foreground(ref)
    for name, lr in [('D1', d1), ('Cubic', cubic)]:
        base = F.interpolate(torch.from_numpy(lr.copy())[None,None], size=ref.shape,
                             mode='trilinear', align_corners=False)[0,0].numpy()
        m = metrics(base, ref, mask)
        archived, = [r for r in read(SCREEN/'scores.csv') if
                     (r['subject'],r['operator'],r['method']) == (row['subject'], name, 'interp')]
        check_scores(m, archived, m)
        print('CPU replay', row['subject'], name, m, flush=True)
    return prior


def wait_gpu():
    print('Waiting for an idle RTX 4090', flush=True)
    while True:
        def query(kind, fields):
            result = subprocess.check_output(['nvidia-smi', '--query-'+kind+'='+fields,
                '--format=csv,noheader,nounits'], text=True)
            return list(csv.reader(result.splitlines(), skipinitialspace=True))
        busy = {r[0] for r in query('compute-apps','gpu_uuid') if r}
        for idx, uuid, name, free, util in query('gpu','index,uuid,name,memory.free,utilization.gpu'):
            if '4090' in name and uuid not in busy and int(free) >= 22000 and int(util) <= 5:
                os.environ['CUDA_VISIBLE_DEVICES'] = uuid
                print('Using GPU', idx, uuid, flush=True)
                return
        time.sleep(60)


def train_epoch(net, opt, guard, rows, epoch):
    rng = np.random.default_rng(4300+epoch)
    loc = np.random.default_rng(4400+epoch)
    net.train()
    for count, i in enumerate(rng.permutation(len(rows)), 1):
        d1, cubic, ref = inputs(rows[i])
        threshold = .1*np.percentile(d1[d1>0], 99)
        for j in range(8):
            for _ in range(64):
                pos = [int(loc.integers(0,n-15)) for n in d1.shape]
                if j%4 == 0 or (d1[tuple(slice(s,s+16) for s in pos)] > threshold).mean() >= .25:
                    break
            batch = sample((cubic, ref), rng, pos)
            opt.zero_grad()
            loss = F.l1_loss(predictions(net, 'arssr', batch), batch[-1])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), float('inf'), error_if_nonfinite=True)
            delta = guard.step(opt)
            if count == 1 and j == 0:
                print(f'Epoch {epoch+1} first step L1 {loss.item():.6f} parameter delta {delta:.3g}', flush=True)
        if count%24 == 0:
            print(f'Epoch {epoch+1} training {count}/{len(rows)} subjects', flush=True)


@torch.inference_mode()
def validate(rows, weights):
    scores = {}
    for row in rows:
        _, cubic, ref = inputs(row)
        x = torch.from_numpy(cubic)[None,None].cuda()
        pred = infer(x, ref.shape, 32768, weights)
        assert np.isfinite(pred).all()
        mask = foreground(ref)
        scores[row['subject']] = float(np.abs(pred[mask]-ref[mask]).mean())
    return scores


def panel(subject, domain, images, key):
    fig, axes = plt.subplots(2,4, figsize=(11,5), constrained_layout=True)
    for col, label in enumerate(('Trilinear','A','B','Reference')):
        for ax, img in zip(axes[:,col], plane_roi(images[key.get(label,label)])):
            ax.imshow(img, cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            ax.axis('off')
        axes[0,col].set_title(label)
    fig.suptitle(f'{subject} | {domain} x2 | shared window [0, 1]')
    fig.savefig(OUT/f'{subject}_{domain}.png', dpi=145)
    plt.close(fig)


@torch.inference_mode()
def review(rows, best):
    records, key = [], {}
    rng = np.random.default_rng(20261123)
    archived = read(SCREEN/'scores.csv')
    e1 = {r['subject']:r for r in read(E1.parent/'review/paired.csv') if r['method']=='arssr'}
    for row in rows:
        subject = row['subject']
        d1, cubic, ref = inputs(row)
        mask = foreground(ref)
        for domain, lr in [('D1',d1), ('Cubic',cubic)]:
            x = torch.from_numpy(lr.copy())[None,None].cuda()
            images = {'Trilinear':F.interpolate(x, size=ref.shape, mode='trilinear',
                                                align_corners=False)[0,0].cpu().numpy()}
            for name, filename in [('D1-trained','frozen_d1.pt'), ('Cubic-trained','best.pt')]:
                images[name] = infer(x, ref.shape, 32768, OUT/filename)
            old = {r['method']:r for r in archived if r['subject']==subject and r['operator']==domain}
            for name, v in images.items():
                m = metrics(v, ref, mask)
                if name == 'Trilinear':
                    check_scores(m, old['interp'], m)
                elif name == 'D1-trained' and domain == 'D1':
                    check_scores(m, e1[subject], ('foreground','full','psnr'))
                elif name == 'Cubic-trained' and domain == 'Cubic':
                    check_scores(m, {'foreground':best['scores'][subject]}, ('foreground',))
                records.append(dict(subject=subject, site=row['site'], domain=domain, method=name, **m))
            records.append(dict(subject=subject, site=row['site'], domain=domain, method='HCP-RDN (archived)',
                                **{k:float(old['sr'][k]) for k in m}))
            case = f'{subject}_{domain}'
            key[case] = dict(zip(('A','B'),rng.permutation(['D1-trained','Cubic-trained']).tolist()))
            panel(subject, domain, dict(images, Reference=ref), key[case])
        print('Reviewed', subject, flush=True)
    save(OUT/'review_key.json', key)
    temp = OUT/'paired.tmp'
    with temp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    temp.replace(OUT/'paired.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if (OUT/'paired.csv').exists() or ((OUT/'plan.json').exists() and not args.resume):
        raise RuntimeError('Existing run: only incomplete runs may resume with --resume')
    prior = preflight()
    wait_gpu()
    torch.manual_seed(42)
    net = ArSSR('ResCNN',128,4,256).cuda()
    with torch.no_grad():
        net.decoder.stage_two[-2].bias.fill_(.1)
    opt = torch.optim.Adam(net.parameters(), lr=.0001)
    guard = UpdateGuard()
    history = []
    def epoch_path(n):
        return OUT/f'epoch_{n}.pt'
    for n in range(6,0,-1):
        if args.resume and epoch_path(n).exists():
            state = torch.load(epoch_path(n), map_location='cpu', weights_only=True)
            history = state['history']
            assert len(history) == n
            net.load_state_dict(state['model'])
            opt.load_state_dict(state['optimizer'])
            guard.streak = state['streak']
            break
    for epoch in range(len(history), 6):
        train_epoch(net, opt, guard, prior['train'], epoch)
        net.eval()
        atomic_save(net.state_dict(), OUT/'evaluation.pt')
        scores = validate(prior['val'], OUT/'evaluation.pt')
        score = float(np.mean(list(scores.values())))
        history.append(dict(epoch=epoch+1, mean=score, scores=scores))
        atomic_save(dict(model=net.state_dict(), optimizer=opt.state_dict(), history=history,
                         streak=guard.streak), epoch_path(epoch+1))
        save(OUT/'validation.json', history)
        print(f'Epoch {epoch+1}/6 validation foreground MAE {score:.6f}', flush=True)
    best = min(history, key=lambda h:h['mean'])
    for source, name in [(epoch_path(best['epoch']), 'best.pt'), (E1/'best.pt','frozen_d1.pt')]:
        atomic_save(torch.load(source, map_location='cpu', weights_only=True)['model'], OUT/name)
    review(prior['val'], best)
    print(f"Completed 9 subjects; selected epoch {best['epoch']}", flush=True)


if __name__ == '__main__':
    main()
