"""Post hoc native LR interpolation comparison, no refitting or registration."""
from pathlib import Path
import json
import zipfile
import numpy as np
import scipy
from scipy import ndimage as ndi
import anisotropic_study as b

OUT = b.RUNS/"leiden_bspline_v1"
CONF = b.RUNS/"leiden_confirm_v1"
DEV = b.RUNS/"leiden_b1_v1"/"paired"


def load(p):
    return json.loads(p.read_text())


def process(s, archive, member, dev):
    folder = OUT/s
    folder.mkdir(exist_ok=True)
    src = (b.LEIDEN if dev else CONF)/s
    refimg = b.nib.load(src/"Reference.nii.gz")
    ref = refimg.get_fdata(dtype=np.float32)
    def volume(path):
        img = b.nib.load(path)
        np.testing.assert_allclose(img.affine,refimg.affine,atol=2e-5)
        return img.get_fdata(dtype=np.float32)
    if dev:
        controls = load(DEV/s/"native.json")
        vs = {"Trilinear":volume(src/"TrilinearOff.nii.gz"),
              "Official":np.load(b.OUT/"A0"/s/"native_Official.npy"),
              "A1":volume(b.OUT/"paired"/s/"A1.nii.gz"),"B1":volume(DEV/s/"B1.nii.gz")}
    else:
        controls = load(src/"scores.json")
        vs = {m:volume(src/(m+".nii.gz")) for m in ("Trilinear","Official","A1","B1")}
    lr = b.image(archive,member)
    low = b.normalize(lr.get_fdata(dtype=np.float32))[0]
    assert low.shape==(160,160,31) and ref.shape==(160,160,113)
    ratio = np.array(low.shape)/ref.shape
    grid = np.diag([*ratio,1.])
    grid[:3,3] = (ratio-1)/2
    np.testing.assert_allclose(lr.affine@grid,refimg.affine,atol=2e-5)
    def resample(order,mode):
        return ndi.affine_transform(low,grid[:3,:3],grid[:3,3],output_shape=ref.shape,
                                    order=order,prefilter=order==3,mode=mode)
    err = float(abs(resample(1,"nearest")-vs["Trilinear"]).max())
    assert err<1e-5,err
    vs["BSpline"] = resample(3,"mirror")
    b.nib.save(b.nib.Nifti1Image(vs["BSpline"],refimg.affine),folder/"BSpline.nii.gz")
    if dev:
        b.nib.save(lr,folder/"lr.nii.gz")
    box = np.s_[40:120,40:120,70:100]
    mask = b.head_mask(vs["Trilinear"]) & (ref>0)
    m = mask[box]
    valid = m[:,:,1:] & m[:,:,:-1]
    g = np.diff(ref[box],axis=2)[valid]
    strong = abs(g)>=np.percentile(abs(g),90)
    scores = []
    for name,v in vs.items():
        vals = b.metrics(v,ref,mask,box)
        e = np.diff(v[box],axis=2)[valid]-g
        vals["SI_strong_MAE"] = float(abs(e[strong]).mean())
        vals["ROI_centered_MAE"] = float(abs((v-ref)[box][m]-vals["ROI_bias"]).mean())
        assert np.isfinite(v).all() and np.isfinite(list(vals.values())).all()
        if name!="BSpline":
            prior = next(r for r in controls if r["method"]==name)
            for k,val in vals.items():
                np.testing.assert_allclose(val,prior[k],atol=2e-6,rtol=0)
        scores.append(dict(subject=s,cohort="development" if dev else "confirmation",method=name,**vals))
    vs["Reference"]=ref
    labels = {k:k for k in ("Trilinear","B-spline","Official","A1","B1","Reference")}
    labels["B-spline"]="BSpline"
    b.panel(folder/"native.png",vs,labels,box,s+" | Native LR | SI scale 3.645",
            load(src/"geometry.json")["window"])
    print(s,"grid and control replay passed",err,flush=True)
    return scores


def main():
    OUT.mkdir(exist_ok=True)
    assert not (OUT/"summary.json").exists()
    files = load(CONF/"plan.json")["series"]
    subjects = b.NATIVE + sorted(files)
    assert len(set(subjects))==9
    files.update(load(b.LEIDEN/"plan.json")["series"])
    plan = dict(subjects=subjects,dev=b.NATIVE,scipy=scipy.__version__,order=3,mode="mirror",
                prefilter=True,clip=False,source=b.digest(Path(__file__)),
                inputs={s:files[s]["acq-lowres"] for s in subjects})
    b.save(OUT/"plan.json",plan)
    rows=[]
    with zipfile.ZipFile(b.RAW/"leiden_v5.zip") as archive:
        for s in subjects:
            rows.extend(process(s,archive,plan["inputs"][s],s in b.NATIVE))
            b.write_csv(OUT/"paired.csv",rows)
    assert len(rows)==45
    b.save(OUT/"summary.json",dict(rows=len(rows),controls=36))


if __name__=="__main__":
    main()
