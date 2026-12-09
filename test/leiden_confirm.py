"""Frozen native-only Leiden confirmation. Registration QC precedes reader acceptance."""
import copy
import csv
import json
import secrets
import zipfile
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
import torch
import torch.nn.functional as F
from leiden_native_dc import (RUNS, RAW, register, image, FLIP, nib, head_mask, save,
                              plt, sitk, digest, write_csv)
import anisotropic_study as base
from leiden_a4 import model

OUT = RUNS/"leiden_confirm_v1"
B1 = RUNS/"leiden_b1_v1"


def run(subject, files, archive, net, a1, b1, key):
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
    assert tuple(shape)==(160,160,113)
    np.testing.assert_allclose(spacing,[1.375,1.375,5],atol=.001)
    mask=head_mask(tri)&(ref>0)
    box=np.s_[40:120,40:120,70:100]
    window=np.percentile(tri[mask],[1,99])
    assert np.isfinite(ref).all() and mask[box].sum()>1000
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
    volumes={"Trilinear":tri,"Reference":ref}
    volumes.update(base.infer(net.encoder,{"Official":net.decoder,"A1":a1},a,ref.shape,"cpu"))
    volumes.update(base.infer(b1.encoder,{"B1":b1.decoder},a,ref.shape,"cpu"))
    m=mask[box]
    valid=m[:,:,1:] & m[:,:,:-1]
    g=np.diff(ref[box],axis=2)[valid]
    strong=abs(g)>=np.percentile(abs(g),90)
    rows=[]
    for name,v in volumes.items():
        assert np.isfinite(v).all()
        nib.save(nib.Nifti1Image(v,affine),folder/(name+".nii.gz"))
        if name=="Reference":
            continue
        vals=base.metrics(v,ref,mask,box)
        e=np.diff(v[box],axis=2)[valid]-g
        vals["SI_strong_MAE"]=float(abs(e[strong]).mean())
        vals["ROI_centered_MAE"]=float(abs((v-ref)[box][m]-vals["ROI_bias"]).mean())
        assert np.isfinite(list(vals.values())).all()
        rows.append(dict(subject=subject,method=name,**vals))
    base.panel(folder/"native.png",volumes,{"Trilinear":"Trilinear",**key,"Reference":"Reference"},
               box,subject+" | Native LR | SI scale 3.645",window)
    save(folder/"scores.json",rows)
    return rows


def main():
    base.manifest()
    files={}
    for r in csv.DictReader((RAW/"t1_3t_inventory.csv").open()):
        group=files.setdefault(r["subject"],{})
        assert r["series"] not in group
        group[r["series"]]=r["member"]
    seen=set(json.loads((base.LEIDEN/"plan.json").read_text())["subjects"])
    subjects=sorted(set(files)-seen)
    assert len(files)==11 and len(subjects)==7 and seen=={"sub-0025","sub-0027","sub-0047","sub-0048"}
    a1sha=digest(base.OUT/"paired.pt")
    bsha=digest(B1/"b1.pt")
    assert a1sha==json.loads((base.OUT/"summary.json").read_text())["checkpoint"]
    assert bsha==json.loads((B1/"summary.json").read_text())["checkpoint"]
    net,a1=model()
    b1=copy.deepcopy(net)
    ck=torch.load(B1/"b1.pt",map_location="cpu",weights_only=True)
    assert ck["epoch"]==6
    b1.load_state_dict(ck["model"])
    assert not torch.equal(net.encoder.output.weight,b1.encoder.output.weight)
    methods=["Official","A1","B1"]
    sources=[Path(__file__),Path("scripts/leiden_confirm.sh"),Path("test/leiden_a4.py"),Path("test/magdeburg_x2.py")]
    plan=dict(subjects=subjects,excluded=sorted(seen),a1=a1sha,b1=bsha,
              baseline=json.loads((base.OUT/"plan.json").read_text()),methods=["Trilinear",*methods],
              primary="B1 vs A1 native ROI and SI strong MAE, blinded sulci and artifacts, registration QC",
              code={p.name:digest(p) for p in sources},series={s:files[s] for s in subjects})
    with zipfile.ZipFile(RAW/"leiden_v5.zip") as archive:
        for s in subjects:
            for k in ("acq-lowres","acq-highres"):
                member=files[s][k]
                assert s in member and k in member and archive.getinfo(member).file_size>0
                img=image(archive,member)
                assert np.isfinite(img.affine).all() and len(img.shape)==3
        manifest=OUT/"plan.json"
        if manifest.exists():
            assert json.loads(manifest.read_text())==plan
        else:
            save(manifest,plan)
        path=OUT/"review_key.json"
        if not path.exists():
            save(path,{s:dict(zip("ABC",secrets.SystemRandom().sample(methods,3))) for s in subjects})
        keys=json.loads(path.read_text())
        if not (OUT/"reader.csv").exists():
            write_csv(OUT/"reader.csv",[dict(subject=s,registration_acceptable="",preferred="",sulci="",artifacts="",notes="") for s in subjects])
        rows=[]
        for s in subjects:
            print("Processing",s,flush=True)
            assert sorted(keys[s].values())==sorted(methods)
            marker=OUT/s/"scores.json"
            rows.extend(json.loads(marker.read_text()) if marker.exists() else run(s,files[s],archive,net,a1,b1,keys[s]))
            write_csv(OUT/"paired.csv",rows)
    assert len(rows)==28 and all((OUT/s/name).is_file() for s in subjects for name in ["native.png","registration.png"])
    save(OUT/"summary.json",dict(subjects=subjects,rows=28,status="pending registration QC and reader review"))


if __name__=="__main__":
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
    main()
