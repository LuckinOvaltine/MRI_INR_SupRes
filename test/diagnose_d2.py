"""D2 validation diagnostic in E1 intensity units; signed errors are SR minus HR."""
import csv
import json
import sys
from pathlib import Path
from datetime import datetime
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage
from formal_e3 import OUT, pair, d2_pair, infer, F

def main():
    out = OUT/datetime.now().strftime('diagnostic_%Y%m%d_%H%M%S')
    out.mkdir()
    rows = json.loads((OUT/'plan.json').read_text())['val']
    with (OUT/'paired.csv').open() as f:
        expected = {(r['subject'],r['method']):float(r['full']) for r in csv.DictReader(f) if r['domain']=='D2'}
    for row in rows:
        subject = row['subject']
        if subject not in ('IXI484','IXI491'):
            continue
        path = row['path_relative_to_data']
        hr = pair(path)[1]
        lr,ref = d2_pair(path)
        gain = np.ptp(hr)/np.ptp(ref)
        offset = hr.min()-gain*ref.min()
        x = torch.from_numpy(lr.copy()).cuda()[None,None]
        plane = hr[len(hr)//2,::-1]
        h,w = plane.shape
        col = w//2
        top = h//5
        # Use only the HR upper callosal border to choose the line landmark.
        profile = plane[:,col-1:col+2].mean(1)
        start = top+27
        edge = start+np.argmax(np.diff(profile[start:top+48]))
        s = slice(edge-5,edge+7)
        labels,_ = ndimage.label(hr>.1*np.percentile(hr[hr>0],99))
        mask = ndimage.binary_fill_holes(labels==1+np.bincount(labels.ravel())[1:].argmax())
        fig,axes = plt.subplots(3,4,figsize=(13,8),constrained_layout=True)
        stats = {}
        for i,name in enumerate(('Reference','Trilinear','D1-trained','D2-trained')):
            if i==0:
                v = hr
            else:
                pred = (F.interpolate(x,size=hr.shape,mode='trilinear',align_corners=False)[0,0].cpu().numpy()
                        if i==1 else infer(x,hr.shape,32768,OUT/('frozen_d1.pt' if i==2 else 'best.pt')))
                v = pred*gain+offset
                np.testing.assert_allclose(np.abs(v-hr).mean(),expected[subject,name],rtol=1e-5)
            p = v[len(hr)//2,::-1]
            e = p-plane
            line = p[:,col-1:col+2].mean(1)
            air = np.s_[4:20,4:20]
            stats[name] = dict(air_ref_max=float(plane[air].max()),air_bias=float(e[air].mean()),
                               edge_max_rise=float(np.diff(line[edge-2:edge+4]).max()),
                               peak_minus_hr=float(line[s].max()-profile[s].max()))
            if i:
                totals = np.zeros(2)
                counts = np.zeros(2)
                for z in range(0,hr.shape[0]-6,16):
                    a,b = (arr[z:z+22].astype(np.float64) for arr in (hr,v))
                    def avg(arr):
                        return ndimage.uniform_filter(arr,7)[3:-3,3:-3,3:-3]
                    ma,mb = avg(a),avg(b)
                    sim = ((2*ma*mb+.0001)*(2*(avg(a*b)-ma*mb)+.0009))/((ma**2+mb**2+.0001)*(avg(a*a)+avg(b*b)-ma**2-mb**2+.0009))
                    inside = mask[z:z+22][3:-3,3:-3,3:-3]
                    for k,region in enumerate((inside,~inside)):
                        totals[k] += sim[region].sum()
                        counts[k] += region.sum()
                stats[name].update(ssim_in=totals[0]/counts[0],ssim_out=totals[1]/counts[1],outside_fraction=counts[1]/counts.sum())
            for ax in axes[:2,i]:
                ax.axis('off')
            axes[0,i].imshow(p,cmap='gray',vmin=0,vmax=1)
            axes[0,i].plot([col,col],[s.start,s.stop-1],'c-')
            axes[0,i].add_patch(plt.Rectangle((4,4),16,16,fill=False,color='yellow'))
            axes[0,i].set_title(name)
            err=axes[1,i].imshow(e[top:top+72,col-36:col+36],cmap='RdBu_r',vmin=-.12,vmax=.12,interpolation='nearest')
            axes[2,i].plot(range(s.start,s.stop),profile[s],'k--',label='HR')
            axes[2,i].plot(range(s.start,s.stop),line[s],'.-',label=name)
            axes[2,i].set_ylim(0,1)
            axes[2,i].set_xlabel('HR voxel row')
        fig.colorbar(err,ax=axes[1,:],label='Prediction minus HR')
        fig.suptitle(f'{subject} | D2 x2 | fixed window and reference-defined profile')
        fig.savefig(out/(subject+'.png'),dpi=130)
        plt.close(fig)
        (out/(subject+'.json')).write_text(json.dumps(dict(column=col,edge=int(edge),stats=stats),indent=2))
        print(subject,stats,flush=True)

if __name__=='__main__':
    with torch.inference_mode():
        main()
