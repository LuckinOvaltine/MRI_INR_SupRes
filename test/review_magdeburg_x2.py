"""Predefine HR-only regions, assess local rigid agreement, then compare frozen outputs."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy.io import savemat
from skimage.metrics import structural_similarity
from matplotlib.patches import Rectangle
from magdeburg_x2 import OUT, load_native, head_mask, plt, save_json, write_csv

BOX=(slice(48,304),slice(80,336),slice(144,400))
ROI=(slice(170,183),slice(188,292),slice(245,334))
CORTEX=(slice(170,183),slice(158,263),slice(319,382))
PLANES=((150,176,202),(180,208,236),(220,250,280))


def sections(a):
    for axis,indices in enumerate(PLANES):
        direction=('sagittal','coronal','axial')[axis]
        for idx in indices:
            sl=list(BOX)
            sl[axis]=idx
            yield f'{direction}_{idx}',a[tuple(sl)].T


def prepare():
    if (OUT/'review_plan.json').exists():
        raise FileExistsError('Reference review already prepared')
    lr,hr=load_native()
    G=np.array(json.loads((OUT/'refined_geometry.json').read_text())['hr_to_lr_voxel'])
    low=lr.get_fdata(dtype=np.float32)
    low=(low-low.min())/np.ptp(low)
    ref=hr.get_fdata(dtype=np.float32)
    tri=ndi.affine_transform(low,G[:3,:3],G[:3,3],output_shape=hr.shape,order=1,prefilter=False)
    mask=head_mask(ref)
    inside=ndi.affine_transform(np.ones(lr.shape,'uint8'),G[:3,:3],G[:3,3],output_shape=hr.shape,order=0)>0
    mask &= inside
    # Match the arbitrary MR units with one zero-preserving gain fitted before any learned output.
    gain=float(np.median(tri[mask])/np.median(ref[mask]))
    ref=ref*gain
    lo,hi=np.percentile(tri[BOX],[1,99])
    assert hi>lo and all(np.all(v) for _,v in sections(inside))
    np.save(OUT/'coarse_mask.npy',mask)
    smooth=ndi.gaussian_filter(ref,1.0)
    tests={}
    for n,center in [('pericallosal',(176,245,280)),('parietal',(148,175,303)),('frontal',(199,276,284))]:
        def local(a,delta):
            return a[tuple(slice(c-16+d,c+16+d) for c,d in zip(center,delta))]
        h=local(smooth,(0,0,0)).ravel()
        scores={}
        for delta in np.ndindex(7,7,7):
            shift=tuple(k-3 for k in delta)
            scores[shift]=float(np.corrcoef(h,local(tri,shift).ravel())[0,1])
        best=max(scores,key=scores.get)
        tests[n]=dict(center=center,ncc_at_zero=scores[(0,0,0)],ncc_peak=scores[best],
                      peak_offset_mm=[.5*v for v in best])
    save_json('review_plan.json',dict(HR_gain=gain,window=[float(lo),float(hi)],local_alignment=tests,
              valid_head_voxels=int(mask.sum()),box=[[s.start,s.stop] for s in BOX],roi=[[s.start,s.stop] for s in ROI],
              planes=PLANES,sharpness='shared LR-defined window on nine 128 mm square native-HR planes',
              intensity='LR minmax, HR gain from ratio of registered foreground medians; no per-method adjustment',
              regions='head foreground: HR positive-P99 x0.1 largest connected component filled, eroded two HR voxels; intersect coverage',
              profile='sagittal i=176, j=240, along k=245:334; same line for all methods'))
    print('Reference frozen',tests,flush=True)


def review():
    if (OUT/'fidelity.csv').exists():
        raise FileExistsError('Review already completed')
    plan=json.loads((OUT/'review_plan.json').read_text())
    _,hr=load_native()
    lo,hi=plan['window']
    mask=np.load(OUT/'coarse_mask.npy')
    ref=hr.get_fdata(dtype=np.float32)*plan['HR_gain']
    imgs={n:nib.load(OUT/(n+'.nii.gz')) for n in ('trilinear','official','step768','valid')}
    for img in imgs.values():
        np.testing.assert_allclose(img.affine,hr.affine,atol=1e-5)
        assert img.shape==hr.shape
    valid=np.asarray(imgs.pop('valid').dataobj).astype(bool)
    assert valid[ROI].all() and all(v.all() for _,v in sections(valid))
    mask &= valid
    arrays={n:im.get_fdata(dtype=np.float32) for n,im in imgs.items()}
    arrays['HR']=ref
    cut=176
    assert valid[CORTEX].all()
    fig,axes=plt.subplots(3,4,figsize=(13,8),gridspec_kw={'height_ratios':(1.4,1,.75)},constrained_layout=True)
    fig2,profile=plt.subplots(figsize=(7,3.2),constrained_layout=True)
    sharp={};summary=[]
    for col,(name,v) in enumerate(arrays.items()):
        ax=axes[0,col]
        ax.imshow(v[cut].T,origin='lower',cmap='gray',vmin=lo,vmax=hi,interpolation='nearest')
        ax.add_patch(Rectangle((ROI[1].start,ROI[2].start),104,89,fill=False,color='cyan',lw=.9))
        ax.add_patch(Rectangle((CORTEX[1].start,CORTEX[2].start),105,63,fill=False,color='gold',lw=.9))
        ax.set_title({'HR':'Acquired 0.5 mm HR','trilinear':'Trilinear','official':'Official HCP-RDN','step768':'Decoder step 768'}[name])
        axes[1,col].imshow(v[cut,ROI[1],ROI[2]].T,origin='lower',cmap='gray',vmin=lo,vmax=hi,interpolation='nearest')
        axes[2,col].imshow(v[cut,CORTEX[1],CORTEX[2]].T,origin='lower',cmap='gray',vmin=lo,vmax=hi,interpolation='nearest')
        for cell in axes[:,col]: cell.axis('off')
        profile.plot(np.arange(89)*.5,v[cut,240,ROI[2]],label=name,lw=1.2)
        for label,plane in sections(v):
            sharp[name+'_'+label]=plane
        if name!='HR':
            h=ref[mask]; pred=v[mask]
            delta=pred-h
            summary.append(dict(method=name,coarse_MAE=float(np.mean(abs(delta))),
                coarse_PSNR_unit_range=float(-10*np.log10(np.mean(delta**2))),
                coarse_NCC=float(np.corrcoef(h,pred)[0,1]),
                ROI_MAE=float(np.abs(v[ROI]-ref[ROI]).mean()),
                ROI_SSIM_unit_range=float(structural_similarity(v[ROI],ref[ROI],data_range=1.,win_size=7)),
                cortical_MAE=float(np.abs(v[CORTEX]-ref[CORTEX]).mean()),
                cortical_SSIM_unit_range=float(structural_similarity(v[CORTEX],ref[CORTEX],data_range=1.,win_size=7))))
    profile.set(xlabel='Superior distance along fixed profile (mm)',ylabel='LR-normalized signal')
    profile.legend();fig2.savefig(OUT/'profile.png',dpi=150);plt.close(fig2)
    fig.savefig(OUT/'reconstructions.png',dpi=170);plt.close(fig)
    savemat(str(OUT/'planes.mat'),sharp)
    write_csv(OUT/'fidelity.csv',summary)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['prepare','review'])
    {'prepare':prepare,'review':review}[p.parse_args().stage]()
