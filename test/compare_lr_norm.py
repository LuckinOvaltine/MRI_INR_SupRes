"""Compare LR-only scaling at fixed x2 degradation on the development inventory."""
import csv
from datetime import datetime, timezone
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter


def run(data):
    out = data/'runs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_norm24')
    out.mkdir()
    rows = []
    cases = ['IXI014','IXI015','IXI027','IXI035']
    fig, axes = plt.subplots(4,3,figsize=(9,12),constrained_layout=True)
    for row in csv.DictReader((data/'processed/IXI/t1_first_24.csv').open()):
        img = nib.load(data/row['path_relative_to_data'])
        raw = img.get_fdata(dtype=np.float32)
        ref = raw[tuple(slice(0,n-n%2) for n in raw.shape)]
        blur = gaussian_filter(ref,0.8,mode='reflect')
        a,b,c = ref.shape
        lr = blur.reshape(a//2,2,b//2,2,c//2,2).mean(axis=(1,3,5))
        lo,hi = lr.min(),lr.max()
        cap = np.percentile(lr[lr>0],99)
        assert hi >= cap > lo
        ratio = (hi-lo)/(cap-lo)
        rows.append(dict(subject=row['subject'],site=row['site'],lr_min=lo,lr_max=hi,positive_p99=cap,
                         gain=ratio,lr_over_cap_pct=100*np.mean(lr>cap),reference_over_cap_pct=100*np.mean(ref>cap)))
        if row['subject'] in cases:
            grid=np.diag([2.,2.,2.,1.]); grid[:3,3]=0.5
            view=nib.as_closest_canonical(nib.Nifti1Image(lr,img.affine@grid))
            plane=np.asarray(view.dataobj)[:,view.shape[1]//2,:].T
            zoom=nib.affines.voxel_sizes(view.affine)
            for ax,arr,title in zip(axes[cases.index(row['subject'])],[(plane-lo)/(hi-lo),(plane-lo)/(cap-lo),plane>cap],['Min-max','P99 (display clipped)','Above P99']):
                ax.imshow(arr,origin='lower',cmap='gray',vmin=0,vmax=1,aspect=zoom[2]/zoom[0])
                ax.set_title(row['subject']+' | '+title); ax.axis('off')
    assert len({r['subject'] for r in rows}) == 24
    fig.savefig(out/'comparison.png',dpi=110); plt.close(fig)
    with (out/'results.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    print(out)
    for site in ['Guys','HH','IOP']:
        vals=[r['gain'] for r in rows if r['site']==site]
        print(site,np.min(vals),np.median(vals),np.max(vals))
    for key in ['lr_over_cap_pct','reference_over_cap_pct']:
        print(key,min(r[key] for r in rows),max(r[key] for r in rows))


if __name__=='__main__':
    run(Path(__file__).resolve().parents[1]/'data')
