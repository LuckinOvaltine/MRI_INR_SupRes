"""Native Leiden 3T through-plane pilot. One frozen rigid alignment per participant."""
import csv
import gzip
import hashlib
import json
import platform
import zipfile
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage.metrics import structural_similarity as ssim
from magdeburg_x2 import ROOT, RUNS, WEIGHT, ArSSR, F, FLIP, digest, head_mask, itk, nib, plt, sitk, torch, transform_matrix, write_csv
from consistency_x2 import RIDGE_RATIO, reconstruct

OUT = RUNS/"leiden_native_dc_v1"
RAW = ROOT/"data/raw/Leiden_3T_64mT"
N = 4


def save(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def image(archive, member):
    img = nib.Nifti1Image.from_bytes(gzip.decompress(archive.read(member)))
    orient = nib.orientations.ornt_transform(nib.io_orientation(img.affine),
                                               nib.orientations.axcodes2ornt(("L","A","S")))
    return img.as_reoriented(orient)


def register(lr, hr):
    fixed, moving = itk(lr), itk(hr)
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(48)
    reg.SetMetricSamplingStrategy(reg.REGULAR)
    reg.SetMetricSamplingPercentage(.35,1742)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetShrinkFactorsPerLevel([2,1])
    reg.SetSmoothingSigmasPerLevel([2.,1.])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetOptimizerAsRegularStepGradientDescent(1.5,.002,160)
    reg.SetOptimizerScalesFromPhysicalShift()
    tx=sitk.Euler3DTransform()
    tx.SetCenter(fixed.TransformContinuousIndexToPhysicalPoint(tuple((np.array(lr.shape)-1)/2)))
    reg.SetInitialTransform(tx,inPlace=True)
    reg.Execute(fixed,moving)
    return transform_matrix(tx)


def layer_operator(nlow, nhigh):
    scale=nhigh/nlow
    i=np.arange(nhigh)
    left=np.arange(nlow)[:,None]*scale
    overlap=np.maximum(0,np.minimum(left+scale,i+1)-np.maximum(left,i))/scale
    mat=overlap@ndi.gaussian_filter1d(np.eye(nhigh),.4*scale,axis=0,mode="reflect")
    np.testing.assert_allclose(mat.sum(1),1,atol=1e-10)
    eig=mat@mat.T
    ridge=RIDGE_RATIO*np.linalg.eigvalsh(eig)[-1]
    back=np.linalg.solve(eig+ridge*np.eye(nlow),mat)
    return mat,back,ridge


@torch.inference_mode()
def run(subject, files, archive, model):
    folder=OUT/subject
    folder.mkdir(exist_ok=True)
    lr,hr=[image(archive,files[key]) for key in ("acq-lowres","acq-highres")]
    spacing=nib.affines.voxel_sizes(lr.affine)
    assert spacing.argmax()==2 and np.isclose(spacing[0],spacing[1],rtol=.02)
    shape=list(lr.shape)
    shape[2]=round(shape[2]*spacing[2]/spacing[0])
    ratio=np.array(lr.shape)/shape
    T=np.diag([*ratio,1.])
    T[:3,3]=(ratio-1)/2
    affine=lr.affine@T
    rigid=register(lr,hr)
    G=np.linalg.inv(hr.affine)@FLIP@rigid@FLIP@affine
    raw=hr.get_fdata(dtype=np.float32)
    hs=nib.affines.voxel_sizes(hr.affine)
    target=nib.affines.voxel_sizes(affine)
    smooth=ndi.gaussian_filter(raw,.425*np.sqrt(np.maximum(0,(target.mean()/hs)**2-1)))
    def resample(transform):
        return ndi.affine_transform(smooth,transform[:3,:3],transform[:3,3],output_shape=shape,order=1,prefilter=False)
    ref=resample(G)
    before=resample(np.linalg.inv(hr.affine)@affine)
    a=lr.get_fdata(dtype=np.float32)
    a=(a-a.min())/np.ptp(a)
    x=torch.from_numpy(a.T.copy())[None,None]
    tri=F.interpolate(x,size=shape[::-1],mode="trilinear",align_corners=False)[0,0].numpy().T
    mask=head_mask(tri)&(ref>0)&(before>0)
    assert mask.sum()>1000
    ref*=np.median(tri[mask])/np.median(ref[mask])
    # Predeclared superior parasagittal box relative to head-mask bounds, independent of SR.
    lo,hi=np.array(np.where(mask)).min(1),np.array(np.where(mask)).max(1)
    extent=hi-lo
    box=tuple(slice(int(l+u*d),int(l+v*d)+1) for l,d,u,v in zip(lo,extent,[.55,.40,.73],[.60,.70,.90]))
    local=mask[box]
    assert local.sum()>50
    mid=(box[0].start+box[0].stop)//2
    window=np.percentile(tri[mask],[1,99])
    qc=[float(np.corrcoef(tri[mask],v[mask])[0,1]) for v in (before,ref)]
    save(folder/"geometry.json",dict(target_shape=shape,target_spacing=target.tolist(),lr_spacing=spacing.tolist(),
        lr_to_hr_LPS_mm=rigid.tolist(),common_mask_voxels=int(mask.sum()),roi=[(s.start,s.stop) for s in box],
        before_after_NCC=qc,window=window.tolist()))
    fig,axes=plt.subplots(1,3,figsize=(9,3),constrained_layout=True)
    for axis,ax in enumerate(axes):
        cut=lambda v:np.take(v,v.shape[axis]//2,axis=axis).T
        ax.imshow(cut(ref),cmap="gray",origin="lower",vmin=window[0],vmax=window[1])
        ax.contour(cut(tri),levels=np.percentile(tri[mask],[45,80]),colors="cyan",linewidths=.4)
        ax.axis("off")
    fig.suptitle(subject+" | Registered reference with LR contours")
    fig.savefig(folder/"registration.png",dpi=150);plt.close(fig)
    print(subject,"registration NCC",qc,flush=True)
    sr=reconstruct(model,x,shape[::-1],{"Official":model.decoder})["Official"].T
    mat,back,ridge=layer_operator(lr.shape[2],shape[2])
    vals={}
    rows=[]
    for name,base in [("Trilinear",tri),("Official",sr)]:
        residual=a-base@mat.T
        corrected=(base+residual@back).astype(np.float32)
        remain=a-corrected@mat.T
        np.testing.assert_allclose(remain,ridge*np.linalg.solve(mat@mat.T+ridge*np.eye(len(mat)),residual.reshape(-1,len(mat)).T).T.reshape(a.shape),atol=2e-6)
        for tag,v,r in [("Off",base,residual),("DC",corrected,remain)]:
            vals[name+" "+tag]=v
            diff=v-ref
            e=diff[box][local]
            rows.append(dict(subject=subject,method=name,condition=tag,foreground_MAE=float(abs(diff[mask]).mean()),
                ROI_MAE=float(abs(e).mean()),ROI_bias=float(e.mean()),ROI_centered_RMSE=float(e.std()),
                lr_RMSE=float(np.sqrt(np.mean(r*r)))))
            nib.save(nib.Nifti1Image(v,affine),folder/(name+tag+".nii.gz"))
    vals["Reference"]=ref
    nib.save(nib.Nifti1Image(ref,affine),folder/"Reference.nii.gz")
    fig,axes=plt.subplots(2,5,figsize=(13,5),constrained_layout=True)
    for col,(name,v) in enumerate(vals.items()):
        for ax,view in zip(axes[:,col],(v[mid],v[mid,box[1],box[2]])):
            ax.imshow(view.T,origin="lower",vmin=window[0],vmax=window[1],cmap="gray",interpolation="nearest")
            ax.axis("off")
        axes[0,col].set_title(name)
    fig.suptitle(subject+" | Sagittal view and superior ROI")
    fig.savefig(folder/"comparison.png",dpi=160);plt.close(fig)
    save(folder/"scores.json",rows)
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/"summary.json").exists(): raise RuntimeError("Complete")
    files={}
    for r in csv.DictReader((RAW/"t1_3t_inventory.csv").open()):
        files.setdefault(r["subject"],{})[r["series"]]=r["member"]
    subjects=sorted(files,key=lambda s:hashlib.sha256(("leiden-dc-v1:"+s).encode()).digest())[:N]
    weight=digest(WEIGHT)
    assert weight==json.loads((RUNS/"magdeburg_native_x2_v1/inference.json").read_text())["official"]
    plan=dict(subjects=subjects,series={s:files[s] for s in subjects},operator="through-plane Gaussian + cell integration, identity in plane",
              ridge_ratio=RIDGE_RATIO,grid="preserve native in-plane sampling and FOV",source=digest(Path(__file__)),
              weight=weight,torch=str(torch.__version__),host=platform.node(),registration="LR-fixed rigid MI; visual QC before acceptance")
    manifest=OUT/"plan.json"
    if manifest.exists(): assert json.loads(manifest.read_text())==plan
    save(manifest,plan)
    model=ArSSR("RDN",128,4,256).eval()
    model.load_state_dict(torch.load(WEIGHT,map_location="cpu",weights_only=True))
    rows=[]
    with zipfile.ZipFile(RAW/"leiden_v5.zip") as archive:
        for s in subjects:
            print("Processing",s,flush=True)
            scores=OUT/s/"scores.json"
            rows.extend(json.loads(scores.read_text()) if scores.exists() else run(s,files[s],archive,model))
            write_csv(OUT/"scores.csv",rows)
    write_csv(OUT/"reader.csv",[dict(subject=s,registration_acceptable="",ROI_landmark="",sulcal_separation="",HR_supported_bright_structure="",dotted_edge_texture="",notes="") for s in subjects])
    save(OUT/"summary.json",dict(subjects=len(subjects),scores=len(rows),status="pending registration and reader review"))


if __name__=="__main__":
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
    main()
