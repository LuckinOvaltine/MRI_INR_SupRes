"""One-subject D1 versus cubic forward operators with frozen HCP RDN."""
import json
import os
from pathlib import Path
import scipy
import nibabel as nib
from compare_hcp_encoders import ROOT, arrays, digest, predict, F, np, torch, ndimage, plt
from heldout_ixi import ssim


def score(v,ref,mask,roi):
    error = v-ref
    return dict(foreground=float(abs(error[mask]).mean()),full=float(abs(error).mean()),
                roi=float(abs(error[len(ref)//2,::-1][roi]).mean()),
                psnr=float(-10*np.log10(np.mean(error**2))),ssim=ssim(v,ref))


def main():
    out = Path(os.environ['RUN_DIR'])
    plan = json.loads((ROOT/'data/runs/e2_formal_v1/plan.json').read_text())
    row, = [r for r in plan['val'] if r['subject']=='IXI491' and r['split']=='val']
    weight = ROOT/'data/weights/ArSSR/ArSSR_RDN.pkl'
    assert digest(weight)=='8dcdc8f2ba7c41e801ebc83530e6ed916dfdf1a0a61c0b102542a7250dc0eaff'
    prior = json.loads((ROOT/'data/runs/hcp_pair_v1/results.json').read_text())
    records = []
    arms = ('D1','Cubic (author grid)','Cubic (D1 grid)')
    meta = dict(subject=row,source_sha256=digest(ROOT/'data'/row['path_relative_to_data']),
                weights=digest(weight),script=digest(Path(__file__)),torch=str(torch.__version__),
                scipy=scipy.__version__,device='cpu',scales=[2,3],arms=arms,
                normalization='same D1 LR minmax for all arms per scale; no clipping',
                roi='fixed middle sagittal, superior-up; previous 72x72 box; upper half detail')
    (out/'plan.json').write_text(json.dumps(meta,indent=2))
    for scale in (2,3):
        d1,ref = arrays(row,scale)
        ref = np.ascontiguousarray(ref)
        h,w = ref.shape[1:]
        roi = np.s_[h//5:h//5+72,w//2-36:w//2+36]
        detail = np.s_[:36,8:64]
        hr_plane = ref[len(ref)//2,::-1][roi]
        labels,_ = ndimage.label(ref>.1*np.percentile(ref[ref>0],99))
        mask = ndimage.binary_fill_holes(labels==1+np.bincount(labels.ravel())[1:].argmax())
        fig,axes = plt.subplots(3,5,figsize=(14,7),constrained_layout=True)
        for i,name in enumerate(arms):
            print(f'Scale {scale}, {name}',flush=True)
            if i==0:
                lr = d1
            else:
                lr = ndimage.zoom(ref,1/scale,order=3,grid_mode=(i==2),mode='reflect' if i==2 else 'constant')
            assert lr.shape==d1.shape
            x = torch.from_numpy(lr.copy())[None,None]
            base = F.interpolate(x,size=ref.shape,mode='trilinear',align_corners=False)[0,0].numpy()
            sr = predict(x,ref.shape,'RDN')
            geom = score(sr,ref,mask,roi)
            if i==0:
                saved, = [r for r in prior if r['case']==f'IXI491_x{scale}' and r['encoder']=='RDN']
                for k in ('full','foreground','psnr','ssim'):
                    np.testing.assert_allclose(geom[k],saved[k],rtol=1e-5,atol=1e-7)
            # Native LR displayed with nearest pixel replication, on the model's query grid.
            mid = len(ref)//2
            native = lr[mid//scale].repeat(scale,0).repeat(scale,1)[::-1][roi]
            bp = base[mid,::-1][roi]
            sp = sr[mid,::-1][roi]
            panels = [native,bp,sp,hr_plane,sp-hr_plane]
            for j,(ax,img) in enumerate(zip(axes[i],panels)):
                signed = j==4
                ax.imshow(img,cmap='RdBu_r' if signed else 'gray',vmin=-.12 if signed else 0,
                          vmax=.12 if signed else 1,interpolation='nearest')
                ax.set_xticks([])
                ax.set_yticks([])
                if i==0:
                    ax.set_title(['LR (nearest)','Trilinear','HCP RDN','HR','SR minus HR'][j])
            axes[i,0].set_ylabel(name)
            records.append(dict(scale=scale,operator=name,lr_range=[float(lr.min()),float(lr.max())],
                                interp=score(base,ref,mask,roi),sr=geom,
                                superior_roi_interp_mae=float(abs(bp[detail]-hr_plane[detail]).mean()),
                                superior_roi_sr_mae=float(abs(sp[detail]-hr_plane[detail]).mean())))
            (out/'results.json').write_text(json.dumps(records,indent=2))
        fig.suptitle(f'IXI491 x{scale} | fixed callosal and superior sulcal ROI | common window [0,1]')
        fig.savefig(out/f'IXI491_x{scale}.png',dpi=145)
        plt.close(fig)
    print('All six comparisons complete.',flush=True)


if __name__=='__main__':
    with torch.inference_mode():
        main()
