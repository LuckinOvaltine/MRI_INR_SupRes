"""Post hoc input diagnostics on the two reviewed Leiden pairs, without fitting."""
import json
import platform
import zipfile
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

import anisotropic_study as study
from leiden_forward_review import operators
from leiden_dc_ablation import metrics
from leiden_native_dc import OUT, RAW, RUNS, digest, head_mask, image, nib, plt, save, write_csv


DEST = RUNS / "leiden_input_gap_v2"
ROI = np.s_[40:120, 40:120, 70:100]
LABELS = ("Reference", "Box LR", "Acquired LR")
COLORS = ("#424951", "#2674ab", "#be5727")


def spectrum(v, axis, pitch):
    # Full FOV gives identical physical frequency bins for both z sample counts.
    # Smooth taper on a central volume avoids hard mask edges.
    xyz = np.ogrid[tuple(slice(0, n) for n in v.shape)]
    window = 1.
    for i, n in enumerate(v.shape):
        u = ((xyz[i]+.5)/n - (.56 if i == 2 else .5)) / (.37 if i == 2 else .29)
        window = window * np.where(abs(u)<1, np.cos(.5*np.pi*u)**2, 0.)
    w = np.moveaxis(window, axis, -1)
    x = np.moveaxis(v, axis, -1)
    avg = (w*x).sum(-1, keepdims=True)/np.maximum(w.sum(-1, keepdims=True), 1e-15)
    coeff = np.fft.rfft(w*(x-avg), axis=-1)
    coeff[...,1:(None if x.shape[-1]%2 else -1)] *= np.sqrt(2.)
    p = (abs(coeff)**2).sum((0, 1))
    f = np.fft.rfftfreq(x.shape[-1], pitch)
    return f[1:], p[1:]/p[1:].sum(), coeff[...,1:]


def edge_profiles(volumes, mask, axis, pitch):
    # Shared edge sites selected from the average LR interpolant. Orient dark to bright.
    mean = (volumes[1]+volumes[2])/2
    radius = 5 if axis == 2 else 3
    offsets = np.arange(-radius, radius+1)
    grad = np.gradient(mean, axis=axis)
    valid = ndi.minimum_filter1d(mask.astype('uint8'), len(offsets), axis=axis).astype(bool)
    peaks = (abs(grad) == ndi.maximum_filter1d(abs(grad), 5, axis=axis))
    selected = valid & peaks & (abs(grad) >= np.percentile(abs(grad[valid]), 95))
    index = np.array(np.where(selected))
    direction = np.sign(grad[selected]).astype(int)
    coords = np.repeat(index[:, :, None], len(offsets), axis=2)
    coords[axis] += direction[:, None]*offsets
    curves = np.stack([v[tuple(coords)] for v in volumes])
    # Drop peaks with a reversal before reaching the endpoint on the paired average.
    keep = np.diff(curves[1:].mean(0), axis=1).min(1) >= -0.003
    assert keep.sum() > 30
    profiles = curves[:, keep].mean(1)
    return pitch*offsets, profiles, int(keep.sum())


def fine_variation(box, native, mask):
    # Shared low-texture 2x2 in-plane blocks, no assumption of a noise distribution.
    valid = ndi.minimum_filter(mask.astype('uint8'), size=(5,5,1)).astype(bool)
    smooth = ndi.gaussian_filter((box+native)/2, (1,1,0))
    local_range = ndi.maximum_filter(smooth,(5,5,1))-ndi.minimum_filter(smooth,(5,5,1))
    valid &= local_range <= np.percentile(local_range[valid], 20)
    result = []
    for v in (box,native):
        hh = (v[1:,1:]+v[:-1,:-1]-v[1:,:-1]-v[:-1,1:])/2
        z = hh[valid[:-1,:-1]]
        result.append(float(np.median(abs(z-np.median(z)))))
    return int(z.size), result


def review(s, archive, member):
    src = OUT/s
    lr = image(archive, member)
    ref = nib.load(src/"Reference.nii.gz")
    hr = ref.get_fdata(dtype=np.float32)
    native = study.normalize(lr.get_fdata(dtype=np.float32))[0]
    ratio = np.array(hr.shape)/native.shape
    grid = np.diag([*ratio, 1.])
    grid[:3,3] = (ratio-1)/2
    np.testing.assert_allclose(ref.affine @ grid, lr.affine, atol=2e-5)
    assert native.shape == (160,160,31) and hr.shape == (160,160,113)
    box = study.degrade(hr, (2,), study.SCALES["x3p64"])
    weights = operators(113,31)[1]
    np.testing.assert_allclose(box, hr @ weights.T, atol=2e-7)
    def up(v):
        x = study.torch.from_numpy(v.T.copy())[None,None]
        return study.F.interpolate(x, size=hr.shape[::-1], mode="trilinear", align_corners=False)[0,0].numpy().T
    low, gain, offset = study.normalize(box)
    volumes = (hr, up(low)*gain+offset, up(native))
    mask = head_mask(volumes[2]) & (hr>0)
    for tag,v in zip(("x3p64","native"), volumes[1:]):
        prev = json.loads((study.OUT/"A0"/s/(tag+".json")).read_text())
        baseline = next(r for r in prev if r["method"]=="Trilinear")
        for k,val in metrics(v,hr,mask,ROI).items():
            np.testing.assert_allclose(val, baseline[k], atol=1e-7, rtol=0)
    centers = (np.arange(31)+.5)*ratio[2]
    head = head_mask(native) & (((hr>0).astype(float) @ weights.T)>.99999)
    region = np.zeros_like(head)
    region[40:120,40:120,:] = (centers>=70)&(centers<100)
    region &= head
    rows = []
    for name,m in (("head",head),("superior",region)):
        x,y = box[m],native[m]
        err = y-x
        n,mad = fine_variation(box,native,m)
        rows.append(dict(subject=s, region=name, voxels=int(m.sum()), box_mean=float(x.mean()),
                         native_mean=float(y.mean()), bias=float(err.mean()), mae=float(abs(err).mean()),
                         centered_mae=float(abs(err-err.mean()).mean()), corr=float(np.corrcoef(x,y)[0,1]),
                         blocks=n, box_HH_MAD=mad[0], native_HH_MAD=mad[1]))
    edge_mask = np.zeros_like(mask)
    edge_mask[ROI] = mask[ROI]
    fig, axes = plt.subplots(3,3,figsize=(13,10), layout="constrained",
                             gridspec_kw={"height_ratios":[.85,1,1]})
    lo,hi = json.loads((src/"geometry.json").read_text())["window"]
    for ax,v,name in zip(axes[0],volumes,["Registered reference","Box LR + trilinear","Acquired LR + trilinear"]):
        ax.imshow(v[80,32:128,48:104].T,origin="lower",cmap="gray",vmin=lo,vmax=hi,interpolation="nearest")
        ax.set_title(name)
        ax.axis("off")
    freq_rows, profile_rows, summary, bands = [], [], [], []
    pitches = nib.affines.voxel_sizes(lr.affine)
    for axis,title in enumerate(("Left–right","Anterior–posterior","Inferior–superior")):
        pitch = nib.affines.voxel_sizes(ref.affine)[axis]
        mm, curves, count = edge_profiles(volumes,edge_mask,axis,pitch)
        nyq = .5/pitches[axis]
        for j,v in enumerate((hr,box,native)):
            f,p,c = spectrum(v,axis,pitch if j==0 else pitches[axis])
            if j==1:
                box_c,box_p = c,p
            if j==2:
                for lower,upper in [(0,.5),(.5,.8),(.8,1.01)]:
                    take = (f/nyq >= lower-1e-8)&(f/nyq < upper-1e-8)
                    x,y = box_c[...,take], c[...,take]
                    corr = np.vdot(x,y).real/(np.linalg.norm(x)*np.linalg.norm(y))
                    bands.append(dict(subject=s,axis=title,lower=lower,upper=min(upper,1),
                                      bins=int(take.sum()),box_fraction=box_p[take].sum(),
                                      native_fraction=p[take].sum(),alignment=corr))
            common = f <= nyq+1e-6
            band = (f >= .5*nyq)&common
            line = curves[j]
            label = LABELS[j]
            summary.append(dict(subject=s,axis=title,source=label,upper_half_fraction=p[band].sum()/p[common].sum(),
                                above_lr_nyquist=p[~common].sum(), edges=count,
                                contrast=line[-1]-line[0],center_slope=(line[len(mm)//2+1]-line[len(mm)//2-1])/(2*pitch)))
            axes[1,axis].semilogy(f,p,color=COLORS[j],label=label)
            axes[2,axis].plot(mm,line,color=COLORS[j],marker=".",label=label)
            freq_rows.extend(dict(subject=s,axis=title,source=label,cycles_mm=u,fraction=q) for u,q in zip(f,p))
            profile_rows.extend(dict(subject=s,axis=title,source=label,mm=u,intensity=q) for u,q in zip(mm,line))
        axes[1,axis].set_title(title)
        axes[1,axis].set_xlabel("Spatial frequency (cycles/mm)")
        axes[1,axis].axvline(nyq,ls=":",color="0.5")
        axes[1,axis].set_xlim(0,nyq*1.2)
        axes[2,axis].set_xlabel("Distance from edge (mm)")
        axes[2,axis].set_title(f"Mean profile  |  {count} sites")
        for ax in axes[1:,axis]:
            ax.grid(alpha=.15)
    axes[1,0].set_ylabel("Fraction of non-DC power")
    axes[2,0].set_ylabel("Intensity (a.u.)")
    axes[1,0].legend(frameon=False)
    fig.suptitle(f"{s}   |   Input comparison at 1.375 × 1.375 × 5 mm",fontsize=16)
    fig.savefig(DEST/(s+".png"),dpi=125)
    plt.close(fig)
    return rows,summary,freq_rows,profile_rows,bands


if __name__=="__main__":
    plan = json.loads((OUT/"plan.json").read_text())
    DEST.mkdir(exist_ok=False)
    with zipfile.ZipFile(RAW/"leiden_v5.zip") as archive:
        data = [review(s,archive,plan["series"][s]["acq-lowres"]) for s in study.NATIVE]
    for file,pairs in zip(("intensity","direction","power","profiles","bands"),zip(*data)):
        write_csv(DEST/(file+".csv"),pairs[0]+pairs[1])
    save(DEST/"summary.json",dict(subjects=study.NATIVE,host=platform.node(),script=digest(Path(__file__)),
        original_plan=digest(study.OUT/"plan.json"),inputs="Original LR and 113 to 31 Box in calibrated units",
        checks="LR affine, independent Box integral, historical Trilinear metrics within 1e-7",
        frequencies="Tapered line spectra, non-DC. Upper half normalized within the LR band.",
        profiles="Superior ROI, paired LR edge peaks after trilinear interpolation. Descriptive sites only.",
        variation="In-plane diagonal Haar MAD in pooled low-range blocks. Not an estimate of noise sigma."))
