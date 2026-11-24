"""Single endpoint IXI decoder adaptation, with a frozen HCP-RDN replay control."""
import copy
import csv
import json
from pathlib import Path

import numpy as np
import torch
from cubic_x2 import (ArSSR, E1, F, ROOT, RUNS, SCREEN, UpdateGuard, atomic_save,
                      check_scores, digest, foreground, inputs, metrics, plane_roi,
                      plt, read, save, train_epoch, wait_gpu)

OUT = RUNS / 'rdn_decoder_x2_v1'
WEIGHT = ROOT/'data/weights/ArSSR/ArSSR_RDN.pkl'


def write_csv(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


@torch.inference_mode()
def reconstruct(net, lr, shape, decoders):
    # Both endpoints share an exactly frozen encoder; use the archive's CPU grid.
    features = net.encoder(lr)
    dims = torch.tensor(shape)
    predictions = {k:np.empty(shape, np.float32) for k in decoders}
    for start in range(0, int(np.prod(shape)), 32768):
        idx = torch.arange(start, min(start+32768, int(np.prod(shape))))
        ijk = torch.stack((idx//(shape[1]*shape[2]), idx//shape[2]%shape[1], idx%shape[2]), -1)
        coords = (2*(ijk.float()+.5)/dims-1)[None]
        sampled = F.grid_sample(features, coords.flip(-1)[:,None,None], align_corners=False)
        query = torch.cat((sampled[0,:,0,0].T, coords[0]), -1)
        for name, decoder in decoders.items():
            predictions[name].ravel()[start:start+len(idx)] = decoder(query).flatten().numpy()
    return predictions


def gallery(subject, volumes, key):
    fig, axes = plt.subplots(2,4, figsize=(11,5), constrained_layout=True)
    for col, label in enumerate(('Trilinear','A','B','HR')):
        for ax, view in zip(axes[:,col], plane_roi(volumes[key.get(label,label)])):
            ax.imshow(view, cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            ax.axis('off')
        axes[0,col].set_title(label)
    fig.suptitle(f'{subject} | Cubic x2 | shared window [0, 1]')
    fig.savefig(OUT/f'{subject}_Cubic.png', dpi=145)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'summary.json').exists():
        raise RuntimeError('Completed run')
    prior = json.loads((E1/'plan.json').read_text())
    screen = json.loads((SCREEN/'plan.json').read_text())
    assert screen['weight'] == digest(WEIGHT) and prior['val'] == screen['val']
    assert digest(ROOT/'data/processed/IXI/split_v1.csv') == prior['split']
    assert len(prior['train'])==96 and all(r['split']=='train' for r in prior['train'])
    assert len(prior['val'])==9 and all(r['split']=='val' for r in prior['val'])
    src = Path(__file__)
    plan = dict(train=prior['train'], val=prior['val'], split=prior['split'], seed=42,
                official=screen['weight'], screen=digest(SCREEN/'scores.csv'),
                source=digest(src), sampling_source=digest(src.with_name('cubic_x2.py')),
                torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                operator='centered Cubic x2, shared D1 units', range_psnr_ssim=1,
                endpoints=[0,768], optimizer='Adam decoder only, lr=1e-5, L1',
                decision='review A/B vs HR for narrow sulci and extra edges before unmasking; report paired median and counts; no automatic promotion')
    manifest = OUT/'plan.json'
    if manifest.exists():
        assert json.loads(manifest.read_text()) == plan
    else:
        save(manifest, plan)
    torch.manual_seed(42)
    net = ArSSR('RDN',128,4,256).eval()
    initial = torch.load(WEIGHT, map_location='cpu', weights_only=True)
    net.load_state_dict(initial, strict=True)
    original = copy.deepcopy(net.decoder).eval()
    archived = {(r['subject'],r['method']):r for r in read(SCREEN/'scores.csv') if r['operator']=='Cubic'}
    probe, = [r for r in prior['val'] if r['subject']=='IXI491']
    print('Replaying IXI491 on CPU before training', flush=True)
    _, low, ref = inputs(probe)
    pred = reconstruct(net, torch.from_numpy(low)[None,None], ref.shape, {'official':original})
    replay = metrics(pred['official'], ref, foreground(ref))
    check_scores(replay, archived['IXI491','sr'], replay)
    save(OUT/'replay.json', replay)
    print('Official replay passed', replay, flush=True)
    del pred, low, ref
    endpoint = OUT/'decoder_step768.pt'
    if not endpoint.exists():
        wait_gpu()
        net.encoder.requires_grad_(False)
        net.cuda()
        opt = torch.optim.Adam(net.decoder.parameters(), lr=1e-5)
        train_epoch(net, opt, UpdateGuard(), prior['train'], 0)
        assert all(int(state['step'].item())==768 for state in opt.state.values())
        net.cpu().eval()
        assert all(torch.equal(v, initial['encoder.'+k]) for k,v in net.encoder.state_dict().items())
        assert any(not torch.equal(v, initial['decoder.'+k]) for k,v in net.decoder.state_dict().items())
        atomic_save(net.decoder.state_dict(), endpoint)
        del opt
        torch.cuda.empty_cache()
    net.decoder.load_state_dict(torch.load(endpoint, map_location='cpu', weights_only=True))
    net.eval()
    print('Evaluating step 0 and step 768 on CPU', flush=True)
    key, records, differences, form = {}, [], [], []
    rng = np.random.default_rng(20261124)
    for row in prior['val']:
        subject = row['subject']
        _, lr, ref = inputs(row)
        x = torch.from_numpy(lr)[None,None]
        volumes = reconstruct(net, x, ref.shape, {'official':original,'tuned':net.decoder})
        volumes['Trilinear'] = F.interpolate(x, size=ref.shape, mode='trilinear', align_corners=False)[0,0].numpy()
        mask = foreground(ref)
        scores = {k:metrics(v,ref,mask) for k,v in volumes.items()}
        for k, m in scores.items():
            if k != 'tuned':
                check_scores(m, archived[subject,'sr' if k=='official' else 'interp'], m)
            records.append(dict(subject=subject, site=row['site'], method=k, **m))
        delta = {k:scores['tuned'][k]-v for k,v in scores['official'].items()}
        differences.append(dict(subject=subject, site=row['site'], **delta))
        key[subject] = dict(zip(('A','B'),rng.permutation(['official','tuned']).tolist()))
        gallery(subject, dict(volumes, HR=ref), key[subject])
        for label in ('A','B'):
            form.append(dict(subject=subject, label=label, hr_landmark='', narrow_sulcus_separated='',
                             extra_bright_or_dark_edge='', notes=''))
        print('Reviewed', subject, flush=True)
    write_csv(OUT/'scores.csv', records)
    write_csv(OUT/'paired_tuned_minus_official.csv', differences)
    if not (OUT/'reader.csv').exists():
        write_csv(OUT/'reader.csv', form)
    save(OUT/'review_key.json', key)
    summary = {}
    for k in delta:
        d = np.array([r[k] for r in differences])
        gain = d if k in ('psnr','ssim') else -d
        summary[k] = dict(median_delta=float(np.median(d)), mean_delta=float(d.mean()),
                          improved=int(sum(gain>0)), tied=int(sum(gain==0)), worse=int(sum(gain<0)))
    save(OUT/'summary.json', summary)
    print('Completed nine paired comparisons; reader review pending', flush=True)


if __name__ == '__main__':
    main()
