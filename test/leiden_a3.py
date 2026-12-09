"""Two-case cross-fit of image-domain frequency responses after through-plane Box."""
import json
import platform
import subprocess
import zipfile
from pathlib import Path

import numpy as np
from scipy import fft

import leiden_input_gap as gap
from leiden_native_dc import OUT, RAW, RUNS, digest, head_mask, image, nib, plt, save, write_csv


DEST = RUNS / "leiden_a3_v1"
CASES = ("sub-0047", "sub-0048")
AXES = ("LR", "AP", "SI")
PITCH = (1.375, 1.375, 5.)
NAMES = ("A3-0", "A3-1", "A3-2", "A3-3")


def load_pair(s, archive, member):
    lr = image(archive, member)
    ref = nib.load(OUT/s/"Reference.nii.gz")
    hr = ref.get_fdata(dtype=np.float32)
    actual = gap.study.normalize(lr.get_fdata(dtype=np.float32))[0]
    assert hr.shape == (160,160,113) and actual.shape == (160,160,31)
    np.testing.assert_allclose(nib.affines.voxel_sizes(lr.affine), PITCH, atol=1e-5)
    scale = np.array(hr.shape)/actual.shape
    grid = np.diag([*scale,1.])
    grid[:3,3] = (scale-1)/2
    np.testing.assert_allclose(ref.affine @ grid, lr.affine, atol=2e-5)
    box = gap.study.degrade(hr, (2,), 5/1.375)
    w = gap.operators(113,31)[1]
    np.testing.assert_allclose(hr @ w.T, box, atol=2e-7)
    head = head_mask(actual) & (((hr>0).astype(float) @ w.T) > .99999)
    z = (np.arange(31)+.5)*scale[2]
    roi = np.zeros_like(head)
    roi[40:120,40:120,:] = (z>=70)&(z<100)
    return box, actual, {"head":head, "superior":head & roi}


def spectra(v):
    return [gap.spectrum(v,i,h)[:2] for i,h in enumerate(PITCH)]


def basis(u):
    # u = frequency / LR Nyquist. Smooth roll-off and a disjoint mid-band bump.
    taper = .5-.5*np.cos(np.pi*np.clip((u-.75)/.25,0,1))
    bump = np.sin(np.pi*np.clip((u-.35)/.4,0,1))**2
    return taper, bump


def fit(box_ps, native_ps):
    params = []
    for h,(f,b),(_,n) in zip(PITCH,box_ps,native_ps):
        taper, bump = basis(2*h*f)
        # Fit log amplitude to the normalized power ratio on the source only.
        log_gain = .5*np.log(n/b)
        loss = np.clip(-taper@log_gain/(taper@taper),0,np.log(4))
        boost = np.clip(bump@log_gain/(bump@bump),0,np.log(1.20))
        params.append([float(loss),float(boost)])
    return params


def apply(box, params, arm):
    if arm == 0:
        return box
    v = box.astype(float)
    # DCT-II is the cosine basis of the even extension about outer cell faces.
    for i,(loss,boost) in enumerate(params):
        if arm == 1 and i != 2:
            continue
        n = box.shape[i]
        taper,bump = basis(np.arange(n)/n)
        gain = np.exp(-loss*taper + (boost*bump if arm == 3 else 0))
        assert gain[0] == 1 and gain.min() >= .25-1e-8 and gain.max() <= 1.200001
        x = np.moveaxis(v,i,-1)
        v = np.moveaxis(fft.idct(fft.dct(x, norm="ortho")*gain, norm="ortho"),-1,i)
    np.testing.assert_allclose(v.mean(),box.mean(dtype=float),atol=1e-10)
    return v.astype(np.float32)


def score(v, target, mask):
    e = (v-target)[mask]
    row = dict(n=int(mask.sum()), mae=float(abs(e).mean()), bias=float(e.mean()),
               centered_mae=float(abs(e-e.mean()).mean()), rmse=float(np.sqrt((e**2).mean())))
    for i,axis in enumerate(AXES):
        valid = np.diff(mask.astype(int),axis=i)==0
        valid &= np.take(mask,range(1,mask.shape[i]),axis=i)
        a,b = [np.diff(x,axis=i)[valid]/PITCH[i] for x in (v,target)]
        row[axis+"_grad_mae"] = float(abs(a-b).mean())
        row[axis+"_grad_corr"] = float(np.corrcoef(a,b)[0,1])
        row[axis+"_strong_mae"] = float(abs(a-b)[abs(b)>=np.percentile(abs(b),90)].mean())
    return row


def panel(s, predictions, actual, ps):
    lo,hi = json.loads((OUT/s/"geometry.json").read_text())["window"]
    fig,ax = plt.subplots(3,5,figsize=(15,7.6),layout="constrained",
                          gridspec_kw={"height_ratios":[.58,1,.58]})
    for j,(name,v) in enumerate(zip((*NAMES,"Acquired LR"),[*predictions,actual])):
        view = lambda x: x[80,32:128,13:28].T
        ax[0,j].imshow(view(v),vmin=lo,vmax=hi,cmap="gray",aspect=5/1.375)
        ax[0,j].set_title(name,fontsize=14)
        ax[1,j].imshow(v[32:128,32:128,22].T,vmin=lo,vmax=hi,cmap="gray")
        if j<4:
            err = ax[2,j].imshow(view(v-actual),vmin=-.06,vmax=.06,cmap="RdBu_r",aspect=5/1.375)
        for a in ax[:,j]:
            for im in a.images:
                im.set_interpolation("nearest")
            a.invert_yaxis()
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
    ax[2,4].axis("off")
    fig.colorbar(err,cax=ax[2,4].inset_axes([.08,.48,.84,.12]),orientation="horizontal",label="Simulated − acquired")
    for a,t in zip(ax[:,0],("Sagittal x = 80","Axial z = 22","Signed error")):
        a.set_ylabel(t)
    fig.suptitle(s+"   |   LR inputs on the acquired grid",fontsize=16)
    fig.savefig(DEST/(s+".png"),dpi=115)
    plt.close(fig)
    fig,ax = plt.subplots(1,3,figsize=(13,3.7),layout="constrained")
    for i,a in enumerate(ax):
        for name,col,style,data in zip(NAMES,["#585d62","#c66b27","#207baa","#24805b"],[":","--","-.","-"],ps[:4]):
            f,p = data[i]
            a.plot(f,10*np.log10(p/ps[-1][i][1]),style,color=col,label=name,lw=2)
        a.axhline(0,color="black",lw=.8)
        a.set_title(["Left–right","Anterior–posterior","Inferior–superior"][i])
        a.set_xlabel("Spatial frequency (cycles/mm)")
        a.grid(alpha=.16)
    ax[0].set_ylabel("Relative power error (dB)")
    ax[0].legend(frameon=False,ncol=2)
    fig.suptitle(s+"   |   Simulated versus acquired LR")
    fig.savefig(DEST/(s+"_spectra.png"),dpi=115)
    plt.close(fig)


def main():
    series = json.loads((OUT/"plan.json").read_text())["series"]
    with zipfile.ZipFile(RAW/"leiden_v5.zip") as archive:
        pairs = {s:load_pair(s,archive,series[s]["acq-lowres"]) for s in CASES}
    spec = {s:(spectra(b),spectra(n)) for s,(b,n,_) in pairs.items()}
    params = {s:fit(*spec[s]) for s in CASES}
    previous = gap.study.read(gap.DEST/"intensity.csv")
    DEST.mkdir(exist_ok=False)
    save(DEST/"plan.json",dict(host=platform.node(),revision=subprocess.check_output(
        ["git","rev-parse","HEAD"],text=True).strip(), numpy=np.__version__, axes=AXES,
        code={p.name:digest(p) for p in [Path(__file__),Path(gap.__file__),Path(gap.study.__file__)]},
        references={s:digest(OUT/s/"Reference.nii.gz") for s in CASES},
        archive_members={s:series[s]["acq-lowres"] for s in CASES}, fitted_by_source=params,
        response="log amplitude: -loss * raised cosine 75-100% + boost * sin^2 bump 35-75% Nyquist",
        protocol="Box then LR DCT-II response. SI only / all / all + bump. Other case only. No clipping or intensity fit.",
        metrics="Paired LR units, adjacent valid endpoints per mm, strong = top decile of acquired absolute gradients. Tapered normalized spectra, RMS dB per axis."))
    records,frequencies = [],[]
    for s,source in zip(CASES,CASES[::-1]):
        box,actual,masks = pairs[s]
        assert s!=source
        predictions = [apply(box,params[source],k) for k in range(4)]
        ps = [spec[s][0]]+[spectra(v) for v in predictions[1:]]+[spec[s][1]]
        for k,(name,v) in enumerate(zip(NAMES,predictions)):
            tag = dict(subject=s,fit_subject=source if k else "none",arm=name)
            for region,mask in masks.items():
                row = score(v,actual,mask)
                if not k:
                    old = next(r for r in previous if r["subject"]==s and r["region"]==region)
                    np.testing.assert_allclose(row["mae"],float(old["mae"]),atol=1e-7)
                assert np.isfinite(list(row.values())).all()
                records.append(dict(**tag,region=region,**row))
            for i,(f,p) in enumerate(ps[k]):
                e = 10*np.log10(p/ps[-1][i][1])
                assert np.isfinite(e).all()
                frequencies.append(dict(**tag,axis=AXES[i],rms_db=np.sqrt(np.mean(e**2)),
                                        tail_db=np.sqrt(np.mean(e[f*2*PITCH[i]>=.8-1e-8]**2))))
        panel(s,predictions,actual,ps)
    write_csv(DEST/"spatial.csv",records)
    write_csv(DEST/"spectral.csv",frequencies)
    save(DEST/"summary.json",dict(spatial=len(records),spectral=len(frequencies),baseline_replayed=True))


if __name__=="__main__":
    main()
