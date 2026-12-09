"""Frozen official RDN and E2, matched centered D1/Cubic fractional-scale inputs."""
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
import torch
from cubic_x2 import (ArSSR, F, ROOT, RUNS, SCREEN, check_scores, digest, foreground,
                      inputs, metrics, plt, read, save)
from rdn_decoder_x2 import WEIGHT, reconstruct, write_csv

OUT = RUNS/'fractional_d1_cubic_v2'
E2 = RUNS/'e2_formal_v1'
RATIOS = [(2,1),(7,4),(5,2)]


def overlap(p,q):
    # Integer units of 1/q HR voxel; each LR cell covers p units.
    h = np.arange(p)*q
    l = np.arange(q)[:,None]*p
    return (np.maximum(0,np.minimum(l+p,h+q)-np.maximum(l,h))/p).astype(np.float32)


def make_pair(raw,p,q):
    ref = raw[tuple(slice(0,n-n%p) for n in raw.shape)]
    low = ndimage.gaussian_filter(ref,.4*p/q,mode='reflect')
    w = overlap(p,q)
    np.testing.assert_allclose(w.sum(1,dtype=np.float64),1)
    np.testing.assert_allclose(w.sum(0),q/p,rtol=1e-6)
    for axis in range(3):
        a = np.moveaxis(low,axis,-1)
        blocks = a.reshape(*a.shape[:-1],-1,p)
        low = np.moveaxis((blocks@w.T).reshape(*a.shape[:-1],-1),-1,axis)
    lo,hi = low.min(),low.max()
    assert hi>lo
    return ((low-lo)/(hi-lo)).T, np.ascontiguousarray(((ref-lo)/(hi-lo)).T)


def views(vol,anchor):
    mid,h,w = anchor[0]//2,anchor[1],anchor[2]
    plane = vol[mid,::-1]
    top = h//5-(h-vol.shape[1])
    return plane, plane[top:top+72,w//2-36:w//2+36]


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'summary.json').exists():
        raise RuntimeError('Completed run')
    prior = json.loads((E2/'plan.json').read_text())
    rows = [next(r for r in prior['val'] if r['subject']==s and r['split']=='val')
            for s in ('IXI491','IXI484','IXI307')]
    weights = {'HCP-RDN':WEIGHT,'E2':E2/'best.pt'}
    hashes = {m:digest(f) for m,f in weights.items()}
    assert hashes['HCP-RDN']==json.loads((SCREEN/'plan.json').read_text())['weight']
    assert hashes['E2']=='fccbc5a522c670137f8811fc4cf4e3fa2eb70c6f65e8a37cd710425cb28471bd'
    plan = dict(rows=rows,scales=[p/q for p,q in RATIOS],weights=hashes,source=digest(Path(__file__)),
                units='shared per-subject per-scale D1 LR minmax; no clipping',roi='fixed physical indices from x2 ROI',
                grid='crop high edge to multiple p; scale p/q; LR center s*(j+.5)-.5',
                torch=str(torch.__version__),numpy=np.__version__, split=prior['split'])
    manifest = OUT/'plan.json'
    if manifest.exists():
        assert json.loads(manifest.read_text())==plan
    else:
        save(manifest,plan)
    nets = {}
    for name,filename in weights.items():
        net = ArSSR('RDN' if name=='HCP-RDN' else 'ResCNN',128,4,256).eval()
        net.load_state_dict(torch.load(filename,map_location='cpu',weights_only=True))
        nets[name] = net
    old = read(SCREEN/'scores.csv')
    e2 = read(E2/'paired.csv')
    records = []
    for row in rows:
        subject = row['subject']
        img = nib.load(ROOT/'data'/row['path_relative_to_data'])
        raw = img.get_fdata(dtype=np.float32)
        anchor = tuple(n-n%2 for n in raw.shape[::-1])
        for p,q in RATIOS:
            s = p/q
            case = f'{subject}_x{s:g}'
            result = OUT/(case+'.json')
            if not result.exists():
                d1,ref = make_pair(raw,p,q)
                if s==2:
                    archived,_,hr = inputs(row)
                    np.testing.assert_allclose(d1,archived,atol=1e-6)
                    np.testing.assert_allclose(ref,hr,atol=1e-6)
                    d1,ref = archived,hr
                cubic = ndimage.zoom(ref,1/s,order=3,mode='reflect',grid_mode=True)
                assert cubic.shape==d1.shape
                np.testing.assert_equal(np.array(d1.shape)*p,np.array(ref.shape)*q)
                transform = np.diag([s,s,s,1.])
                transform[:3,3] = (s-1)/2
                affine = img.affine@transform
                lrsize = np.array(d1.shape[::-1])
                for j in [np.full(3,-.5),lrsize-.5,lrsize//2]:
                    np.testing.assert_allclose(nib.affines.apply_affine(affine,j),
                        nib.affines.apply_affine(img.affine,s*(j+.5)-.5),atol=1e-6)
                print('Grid passed',case,ref.shape,d1.shape,flush=True)
                mask = foreground(ref)
                local = []
                for domain,lr in [('D1',d1),('Cubic',cubic)]:
                    x = torch.from_numpy(lr.copy())[None,None]
                    vols = {'Trilinear':F.interpolate(x,size=ref.shape,mode='trilinear',align_corners=False)[0,0].numpy()}
                    for m,net in nets.items():
                        vols.update(reconstruct(net,x,ref.shape,{m:net.decoder}))
                    for m,v in vols.items():
                        values = metrics(v,ref,mask)
                        values['roi'] = float(np.abs(views(v,anchor)[1]-views(ref,anchor)[1]).mean())
                        if s==2 and m!='E2':
                            saved, = [r for r in old if (r['subject'],r['operator'],r['method'])==
                                      (subject,domain,'sr' if m=='HCP-RDN' else 'interp')]
                            check_scores(values,saved,values)
                        if s==2 and m=='E2' and domain=='D1':
                            saved, = [r for r in e2 if r['subject']==subject and float(r['scale'])==2 and r['method']=='arssr']
                            check_scores(values,saved,('foreground','full','psnr'))
                        local.append(dict(subject=subject,site=row['site'],scale=s,domain=domain,method=m,**values))
                    fig,axes = plt.subplots(2,4,figsize=(11,5),constrained_layout=True)
                    for col,(label,v) in enumerate(dict(vols,HR=ref).items()):
                        for ax,view in zip(axes[:,col],views(v,anchor)):
                            ax.imshow(view,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
                            ax.axis('off')
                        axes[0,col].set_title(label)
                    fig.suptitle(f'{case} | {domain} | shared window [0,1]')
                    fig.savefig(OUT/f'{case}_{domain}.png',dpi=145)
                    plt.close(fig)
                save(result,local)
            records.extend(json.loads(result.read_text()))
            print('Completed',case,flush=True)
    write_csv(OUT/'scores.csv',records)
    save(OUT/'summary.json',[dict(domain=d,scale=p/q,method=m,n=3,**{
        k:float(np.mean([r[k] for r in records if (r['domain'],r['scale'],r['method'])==(d,p/q,m)]))
        for k in ('foreground','full','roi','psnr','ssim')}) for p,q in RATIOS
        for d in ('D1','Cubic') for m in ('Trilinear','HCP-RDN','E2')])
    print('Completed 54 records',flush=True)


if __name__=='__main__':
    main()
