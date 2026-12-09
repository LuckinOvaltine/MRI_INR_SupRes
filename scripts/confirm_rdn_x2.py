"""Prospective validation-only comparison of two frozen RDN endpoints."""
import copy
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
import rdn_decoder_x2 as prior
from cubic_x2 import ROOT, RUNS, F, digest, foreground, inputs, metrics, plane_roi, plt, read, save

OUT = RUNS/'rdn_newval_x2_v1'
ENDPOINT = prior.OUT/'decoder_step768.pt'


def cohort():
    split = ROOT/'data/processed/IXI/split_v1.csv'
    original = json.loads((prior.OUT/'plan.json').read_text())
    assert digest(split)==original['split'] and digest(prior.WEIGHT)==original['official']
    used = set()
    for path in RUNS.rglob('*'):
        if OUT in path.parents or path==OUT:
            continue
        used.update(re.findall(r'IXI\d{3}', path.name))
        if path.suffix in ('.json','.csv','.log','.txt','.md') and path.is_file():
            used.update(re.findall(r'IXI\d{3}',path.read_bytes().decode('ascii',errors='ignore')))
    pool = [r for r in read(split) if r['split']=='val' and r['subject'] not in used]
    rows = []
    for site in ('Guys','HH','IOP'):
        candidates = [r for r in pool if r['site']==site]
        candidates.sort(key=lambda r:hashlib.sha256(('rdn-newval-v1:'+r['subject']).encode()).digest())
        assert len(candidates)>=3, (site,len(candidates))
        rows.extend(candidates[:3])
    assert len({r['subject'] for r in rows})==9
    return dict(rows=rows, eligible=len(pool), excluded_validation=sorted(
                r['subject'] for r in read(split) if r['split']=='val' and r['subject'] in used),
                split=digest(split), official=digest(prior.WEIGHT), decoder=digest(ENDPOINT),
                source=digest(Path(__file__)), inference_source=digest(Path(prior.__file__)),
                sampling='lowest SHA256(rdn-newval-v1:subject) per site after historical run exclusions',
                protocol='CPU; centered Cubic x2; D1 intensity units; fixed 72x72 ROI; paired subject deltas; blinded reader')


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'summary.json').exists():
        raise RuntimeError('Already completed')
    manifest = OUT/'plan.json'
    plan = cohort() if not manifest.exists() else json.loads(manifest.read_text())
    if not manifest.exists():
        save(manifest,plan)
    assert plan['source']==digest(Path(__file__)) and plan['inference_source']==digest(Path(prior.__file__))
    assert plan['decoder']==digest(ENDPOINT) and plan['official']==digest(prior.WEIGHT)
    rows = plan['rows']
    print('Locked', [r['subject'] for r in rows],flush=True)
    net = prior.ArSSR('RDN',128,4,256).eval()
    net.load_state_dict(torch.load(prior.WEIGHT,map_location='cpu',weights_only=True))
    tuned = copy.deepcopy(net.decoder)
    tuned.load_state_dict(torch.load(ENDPOINT,map_location='cpu',weights_only=True))
    rng = np.random.default_rng(97124)
    key, form, all_scores, deltas = {}, [], [], []
    for row in rows:
        s = row['subject']
        key[s] = dict(zip(('A','B'),rng.permutation(['official','tuned']).tolist()))
        form.append(dict(subject=s,HR_landmark='',closer_sulcus_A_B_equal_uncertain='',
                         less_grain_A_B_equal_uncertain='',new_edges_A='',new_edges_B='',notes=''))
        path = OUT/(s+'.json')
        if not path.exists():
            _,lr,hr = inputs(row)
            x = torch.from_numpy(lr)[None,None]
            vols = prior.reconstruct(net,x,hr.shape,{'official':net.decoder,'tuned':tuned})
            vols['Trilinear'] = F.interpolate(x,size=hr.shape,mode='trilinear',align_corners=False)[0,0].numpy()
            mask = foreground(hr)
            scores = {m:metrics(v,hr,mask) for m,v in vols.items()}
            vols['HR'] = hr
            fig,axes = plt.subplots(2,4,figsize=(11,5),constrained_layout=True)
            for col,label in enumerate(('Trilinear','A','B','HR')):
                for ax,v in zip(axes[:,col],plane_roi(vols[key[s].get(label,label)])):
                    ax.imshow(v,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
                    ax.axis('off')
                axes[0,col].set_title(label)
            fig.suptitle(f'{s} | Cubic x2 | shared window [0,1]')
            fig.savefig(OUT/(s+'_Cubic.png'),dpi=145)
            plt.close(fig)
            save(path,scores)
        scores = json.loads(path.read_text())
        for m,v in scores.items():
            all_scores.append(dict(subject=s,site=row['site'],method=m,**v))
        delta = {k:scores['tuned'][k]-v for k,v in scores['official'].items()}
        deltas.append(dict(subject=s,site=row['site'],**delta))
        print('Completed',s,flush=True)
    prior.write_csv(OUT/'scores.csv',all_scores)
    prior.write_csv(OUT/'paired.csv',deltas)
    if not (OUT/'reader.csv').exists():
        prior.write_csv(OUT/'reader.csv',form)
    save(OUT/'review_key.json',key)
    summary = {}
    for k in delta:
        d = np.array([r[k] for r in deltas])
        improves = d>0 if k in ('ssim','psnr') else d<0
        summary[k] = dict(mean_delta=float(d.mean()),median_delta=float(np.median(d)),improved=int(improves.sum()),n=len(d))
    save(OUT/'summary.json',summary)
    print('All nine complete',flush=True)


if __name__=='__main__':
    main()
