"""Replay preselected IXI illustrations on GPU, then plot from verified planes on CPU."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'data/runs'
OUT = RUN/'paper_ixi_v1'
IDS = ('IXI392','IXI609','IXI310')
SCALES = (1.5,2,3)


def replay():
    import nibabel as nib
    import heldout_ixi as h
    import torch
    protocol = json.loads((h.OUT/'protocol.json').read_text())
    split = ROOT/'data/processed/IXI/split_v1.csv'
    assert h.digest(split) == protocol['split']
    assert h.digest(h.WEIGHTS['multi']) == protocol['weights']['multi']
    for name,sha in protocol['code'].items():
        assert h.digest(ROOT/name)==sha,name
    selected = h.read(RUN/'paper_architecture_v1/ixi_candidates.csv')
    assert {v['subject'] for v in selected if v['illustration']=='1'}==set(IDS)
    tests = {v['subject']:v for v in h.read(split) if v['split']=='test'}
    scores = h.read(h.OUT/'paired.csv')
    OUT.mkdir(exist_ok=True)
    assert not (OUT/'verified.csv').exists()
    checks = []
    for subject in IDS:
        row = tests[subject]
        img = nib.load(ROOT/'data'/row['path_relative_to_data'])
        raw = img.get_fdata(dtype=np.float32)
        window = np.percentile(raw,99.9)
        orient = nib.orientations.ornt_transform(nib.io_orientation(img.affine),
                                                 nib.orientations.axcodes2ornt(('L','A','S')))
        spacing = nib.affines.voxel_sizes(img.as_reoriented(orient).affine)
        center = (np.array(raw.shape)-1)/2
        for s in SCALES:
            lr,ref = h.arrays(row,s)
            common = raw[tuple(slice(n) for n in ref.T.shape)]
            gain = np.ptp(common)/np.ptp(ref)
            bias = common.min()-gain*ref.min()
            np.testing.assert_allclose(ref.T*gain+bias,common,atol=.002)
            labels,_ = h.ndimage.label(ref>.1*np.percentile(ref[ref>0],99))
            mask = h.ndimage.binary_fill_holes(labels==1+np.bincount(labels.ravel())[1:].argmax())
            def plane(v,factor):
                a=nib.orientations.apply_orientation(v.T,orient)
                pos=(center+.5)/factor-.5
                c=np.where(orient[:,1]>0,pos,np.array(v.T.shape)-1-pos)[np.argsort(orient[:,0])]
                i=int(c[0])
                z=(a[i]*(1-(c[0]-i))+a[i+1]*(c[0]-i)).T
                extent=np.array([-.5-c[1],a.shape[1]-.5-c[1],-.5-c[2],a.shape[2]-.5-c[2]])
                return (z*gain+bias)/window,extent*np.repeat(spacing[1:]*factor,2)
            data = {}
            data['lr'],data['low_extent']=plane(lr,s)
            data['ref'],data['extent']=plane(ref,1)
            with torch.inference_mode():
                x=torch.from_numpy(lr.copy()).cuda()[None,None]
                for name in ('interp','multi'):
                    p=(h.F.interpolate(x,size=ref.shape,mode='trilinear',align_corners=False)[0,0].cpu().numpy()
                       if name=='interp' else h.infer(x,ref.shape,32768,h.WEIGHTS['multi']))
                    stats=h.measure(ref,p,mask)
                    stats.update(outside=float(np.abs(ref[~mask]-p[~mask]).mean()),
                                 nrmse=float(np.sqrt(np.mean((ref-p)**2)/np.mean(ref**2))),ssim=h.ssim(ref,p))
                    old,=[a for a in scores if a['subject']==subject and a['domain']=='D1'
                          and a['method']==name and float(a['scale'])==s]
                    check=dict(subject=subject,scale=s,method=name)
                    for k,v in stats.items():
                        delta=v-float(old[k])
                        assert abs(delta)<(1e-4 if k=='psnr' else 2e-6),(subject,s,name,k,delta)
                        check.update({k:v,k+'_delta':delta})
                    checks.append(check)
                    data[name],_=plane(p,1)
            np.savez_compressed(OUT/f'{subject}_{s}.npz',**data,window=window,spacing=spacing)
            print(subject,s,stats['foreground'],flush=True)
    assert len(checks)==18
    with (OUT/'verified.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=checks[0])
        w.writeheader()
        w.writerows(checks)
    print('Verified',protocol['weights']['multi'])

def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.backends.backend_pdf import PdfPages
    with (OUT/'verified.csv').open() as f:
        checks=list(csv.DictReader(f))
    assert len(checks)==18
    plt.rcParams.update({'font.size':8.5,'pdf.fonttype':42,'text.color':'#20394d'})
    roi = (-52,48,-6,48)
    sites = ['Guy’s','Hammersmith','Institute of Psychiatry']
    panels = [('centres',[(u,2) for u in IDS])] + [(u,[(u,s) for s in SCALES]) for u in IDS]
    with PdfPages(OUT/'review.pdf') as pdf:
        for key,rows in panels:
            fig=plt.figure(figsize=(7.2,9.18))
            for j,name in enumerate(['Low-resolution input','Trilinear interpolation','Multi-scale ArSSR','Reference']):
                fig.text((j+.5)/4,.981,name,weight='bold',ha='center')
            for i,(u,s) in enumerate(rows):
                d=np.load(OUT/f'{u}_{s}.npz')
                top=.949-i*.318
                anchor=np.load(OUT/f'{u}_2.npz')
                a=anchor['ref']
                h,w=np.rint(40/anchor['spacing'][1:][::-1]).astype(int)
                y,x=np.array(a.shape)//2
                vmax=1.2*np.percentile(a[y-h:y+h,x-w:x+w],99)
                label=sites[IDS.index(u)]+'  ·  '+u+'  ·  ×'+str(s)
                fig.text(.006,top+.005,label,weight='bold',color='#006d65')
                for j,k in enumerate(['lr','interp','multi','ref']):
                    for zoom in [False,True]:
                        bounds=roi if zoom else (-110,110,-95,115)
                        height=.103 if zoom else .182
                        bottom=top-.289 if zoom else top-height
                        ax=fig.add_axes([.004+j*.25,bottom,.242,height])
                        ax.imshow(d[k],extent=d['low_extent' if k=='lr' else 'extent'],origin='lower',
                                  interpolation='nearest',cmap='gray',vmin=0,vmax=vmax)
                        ax.set(xlim=bounds[:2],ylim=bounds[2:])
                        ax.axis('off')
                        if not zoom:
                            ax.add_patch(Rectangle((roi[0],roi[2]),roi[1]-roi[0],roi[3]-roi[2],
                                                   ec='#53e2de',fill=False,lw=.75))
                        elif j==3:
                            ax.plot([34,44],[4,4],color='white',lw=1.6)
            pdf.savefig(fig,dpi=400)
            fig.savefig(OUT/f'{key}.png',dpi=400)
            fig.savefig(OUT/f'{key}_preview.png',dpi=135)
            fig.savefig(OUT/f'{key}.pdf',dpi=400)
            plt.close(fig)
    caption = ("Multi-scale three-dimensional MRI super-resolution on held-out IXI scans. "
               "Each example shows the simulated input, trilinear interpolation, a single ArSSR "
               "model trained at all three displayed scales, and the reference. Cyan boxes mark "
               "the enlarged regions. White bars represent 10 mm. The display window is fixed "
               "within each subject. Examples were selected retrospectively near each site's "
               "75th percentile of the mean relative reduction in foreground absolute error "
               "across the three scales. These illustrations do not estimate cohort performance.")
    (OUT/'caption.txt').write_text(caption+'\\n',encoding='utf8')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--replay',action='store_true')
    if parser.parse_args().replay:
        replay()
    else:
        plot()

