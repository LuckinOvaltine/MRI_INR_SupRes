"""Frozen step-768 decoder crossover with the archived fractional comparison."""
import copy
import json
from pathlib import Path

import numpy as np
import torch
import nibabel as nib
from scipy import ndimage
import compare_fractional_scales as frac
import rdn_decoder_x2 as base
from cubic_x2 import ROOT, RUNS, ArSSR, F, check_scores, digest, foreground, inputs, metrics, plt, read, save

OUT = RUNS/'fractional_decoder768_v1'


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'summary.json').exists():
        raise RuntimeError('Completed run')
    prior = json.loads((frac.OUT/'plan.json').read_text())
    frozen = json.loads((RUNS/'rdn_newval_x2_v1/plan.json').read_text())
    endpoint = base.OUT/'decoder_step768.pt'
    assert digest(base.WEIGHT)==prior['weights']['HCP-RDN']==frozen['official']
    assert digest(endpoint)==frozen['decoder']
    assert digest(Path(frac.__file__))==prior['source']
    plan = dict(parent=digest(frac.OUT/'plan.json'),archive=digest(frac.OUT/'scores.csv'),
                replay=digest(base.OUT/'scores.csv'),official=frozen['official'],decoder=frozen['decoder'],
                rows=prior['rows'],scales=prior['scales'],domains=['Cubic','D1'],source=digest(Path(__file__)),
                protocol='same fractional inputs, x2 anchor and fixed native ROI; A/B reader comparison',
                torch=str(torch.__version__))
    manifest = OUT/'plan.json'
    if manifest.exists():
        assert json.loads(manifest.read_text())==plan
    else:
        save(manifest,plan)
    net = ArSSR('RDN',128,4,256).eval()
    net.load_state_dict(torch.load(base.WEIGHT,map_location='cpu',weights_only=True))
    tuned = copy.deepcopy(net.decoder)
    tuned.load_state_dict(torch.load(endpoint,map_location='cpu',weights_only=True))
    archived = read(frac.OUT/'scores.csv')
    anchor = {r['subject']:r for r in read(base.OUT/'scores.csv') if r['method']=='tuned'}
    rng = np.random.default_rng(2511768)
    key,form,extra,paired = {},[],[],[]
    for row in prior['rows']:
        subject = row['subject']
        raw = nib.load(ROOT/'data'/row['path_relative_to_data']).get_fdata(dtype=np.float32)
        native = tuple(n-n%2 for n in raw.shape[::-1])
        for p,q in frac.RATIOS:
            scale = p/q
            if scale==2:
                d1,cubic,hr = inputs(row)
            else:
                d1,hr = frac.make_pair(raw,p,q)
                cubic = ndimage.zoom(hr,1/scale,order=3,mode='reflect',grid_mode=True)
            mask = foreground(hr)
            for domain,lr in [('Cubic',cubic),('D1',d1)]:
                case = f'{subject}_x{scale:g}_{domain}'
                key[case] = dict(zip(('A','B'),rng.permutation(['official','tuned']).tolist()))
                path = OUT/(case+'.json')
                old = {r['method']:r for r in archived if r['subject']==subject and
                       r['domain']==domain and float(r['scale'])==scale}
                if not path.exists():
                    print('Processing',case,flush=True)
                    x = torch.from_numpy(lr.copy())[None,None]
                    vols = base.reconstruct(net,x,hr.shape,{'official':net.decoder,'tuned':tuned})
                    m = {}
                    for name,v in vols.items():
                        m[name] = metrics(v,hr,mask)
                        m[name]['roi'] = float(np.abs(frac.views(v,native)[1]-frac.views(hr,native)[1]).mean())
                    check_scores(m['official'],old['HCP-RDN'],m['official'])
                    if scale==2 and domain=='Cubic':
                        check_scores(m['tuned'],anchor[subject],m['tuned'])
                    vols.update(HR=hr,Trilinear=F.interpolate(x,size=hr.shape,mode='trilinear',align_corners=False)[0,0].numpy())
                    fig,axes = plt.subplots(2,4,figsize=(11,5),constrained_layout=True)
                    for col,label in enumerate(('Trilinear','A','B','HR')):
                        for ax,v in zip(axes[:,col],frac.views(vols[key[case].get(label,label)],native)):
                            ax.imshow(v,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
                            ax.axis('off')
                        axes[0,col].set_title(label)
                    fig.suptitle(case)
                    fig.savefig(OUT/(case+'.png'),dpi=145)
                    plt.close(fig)
                    save(path,m)
                m = json.loads(path.read_text())
                fields = dict(subject=subject,site=row['site'],scale=scale,domain=domain)
                extra.append(dict(**fields,method='RDN-step768',**m['tuned']))
                paired.append(dict(**fields,**{k:v-m['official'][k] for k,v in m['tuned'].items()}))
                form.append(dict(case=case,HR_landmark='',closer_structure='',less_grain='',extra_edges='',notes=''))
                print('Completed',case,flush=True)
    base.write_csv(OUT/'scores.csv',archived+extra)
    base.write_csv(OUT/'paired_tuned_minus_official.csv',paired)
    if not (OUT/'reader.csv').exists():
        base.write_csv(OUT/'reader.csv',form)
    save(OUT/'review_key.json',key)
    summary = []
    for domain in plan['domains']:
        for scale in plan['scales']:
            group = [r for r in paired if r['domain']==domain and r['scale']==scale]
            assert len(group)==3
            summary.append(dict(domain=domain,scale=scale,mean_delta={
                k:float(np.mean([r[k] for r in group])) for k in m['tuned']}))
    save(OUT/'summary.json',summary)
    print('Completed 18 paired conditions',flush=True)


if __name__=='__main__':
    main()
