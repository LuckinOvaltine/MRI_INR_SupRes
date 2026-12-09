"""Frozen Leiden pilot: vary only the through-plane Gaussian before integration."""
import json
import zipfile
from pathlib import Path

import numpy as np
from matplotlib.patches import Rectangle
from scipy import ndimage as ndi

from leiden_native_dc import (OUT, RAW, RIDGE_RATIO, RUNS, digest, head_mask, image,
                              nib, plt, save, write_csv)
from leiden_forward_review import REVIEW, operators


DEST = RUNS / "leiden_dc_ablation_v1"


def correct(base, acquired, matrix):
    gram = matrix @ matrix.T
    ridge = RIDGE_RATIO * np.linalg.eigvalsh(gram)[-1]
    residual = acquired - base @ matrix.T
    back = np.linalg.solve(gram + ridge*np.eye(len(matrix)), matrix)
    result = (base + residual @ back).astype(np.float32)
    remaining = acquired - result @ matrix.T
    np.testing.assert_allclose(remaining @ matrix, ridge*(result-base), atol=2e-6)
    assert np.linalg.norm(remaining) < np.linalg.norm(residual)
    return result


def metrics(vol, ref, mask, box):
    diff = vol-ref
    local = mask[box]
    error = diff[box][local]
    valid = local[:, :, 1:] & local[:, :, :-1]
    g, h = [np.diff(v[box], axis=2)[valid] for v in (vol, ref)]
    return dict(foreground_MAE=float(abs(diff[mask]).mean()), ROI_MAE=float(abs(error).mean()),
                ROI_bias=float(error.mean()), ROI_centered_RMSE=float(error.std()),
                SI_ratio=float(abs(g).mean()/abs(h).mean()), SI_corr=float(np.corrcoef(g, h)[0, 1]),
                SI_difference_MAE=float(abs(g-h).mean()))


def panel(folder, volumes, geo):
    fig, axes = plt.subplots(4, 5, figsize=(15, 11), constrained_layout=True,
                             gridspec_kw={"height_ratios": [1.5, 1, 1, 1]})
    x = geo["sagittal"]
    y0, y1 = geo["roi"][1]
    z0, z1 = geo["roi"][2]
    y = (y0+y1)//2
    k = int(geo["axial_target"])
    w = geo["axial_target"]-k
    low, high = geo["window"]
    limit = .2*(high-low)
    ref = volumes["Reference"][x, y0:y1, z0:z1]
    for col, (label, vol) in enumerate(volumes.items()):
        full, zoom, axial, err = axes[:, col]
        full.set_title(label, fontsize=15)
        full.add_patch(Rectangle((y0-.5, z0-.5), y1-y0, z1-z0, fill=False, ec="#27c2cb"))
        crop = vol[x, y0:y1, z0:z1]
        plane = (1-w)*vol[:, :, k]+w*vol[:, :, k+1]
        for ax, view in [(full, vol[x]), (zoom, crop), (axial, plane[x-22:x+22, y-22:y+22])]:
            ax.imshow(view.T, cmap="gray", vmin=low, vmax=high, origin="lower", interpolation="nearest")
        if label == "Reference":
            err.text(.5, .5, "SR minus reference\nRed: higher\nBlue: lower",
                     ha="center", va="center", transform=err.transAxes)
        else:
            im = err.imshow((crop-ref).T, cmap="RdBu_r", vmin=-limit, vmax=limit,
                            origin="lower", interpolation="nearest")
        for ax in axes[:, col]:
            ax.axis("off")
    fig.colorbar(im, ax=axes[3, :], location="bottom", shrink=.45, pad=.015, extend="both")
    fig.suptitle(folder.name+"  |  Sagittal view, sagittal ROI, axial ROI and sagittal error", fontsize=16)
    fig.savefig(folder/"comparison.png", dpi=160)
    plt.close(fig)


def run(subject, archive, files, geo):
    src = OUT / subject
    folder = DEST / subject
    folder.mkdir(exist_ok=True)
    lr, hr = [image(archive, files[key]) for key in ("acq-lowres", "acq-highres")]
    a = lr.get_fdata(dtype=np.float32)
    a = (a-a.min())/np.ptp(a)
    target = nib.load(src/"Reference.nii.gz")
    ref = target.get_fdata(dtype=np.float32)
    ratio = np.array(ref.shape)/a.shape
    grid = np.diag([*ratio, 1.])
    grid[:3, 3] = (ratio-1)/2
    np.testing.assert_allclose(target.affine @ grid, lr.affine, atol=2e-5)

    def load(name):
        img = nib.load(src/(name+".nii.gz"))
        np.testing.assert_allclose(img.affine, target.affine)
        return img.get_fdata(dtype=np.float32)

    base = load("OfficialOff")
    saved = load("OfficialDC")
    # Recreate the original pre-registration support test using the unrounded affine.
    affine = lr.affine @ np.linalg.inv(grid)
    transform = np.linalg.inv(hr.affine) @ affine
    hs = nib.affines.voxel_sizes(hr.affine)
    pitch = nib.affines.voxel_sizes(affine).mean()
    smooth = ndi.gaussian_filter(hr.get_fdata(dtype=np.float32), .425*np.sqrt(np.maximum(0, (pitch/hs)**2-1)))
    before = ndi.affine_transform(smooth, transform[:3,:3], transform[:3,3], output_shape=ref.shape, order=1)
    mask = head_mask(load("TrilinearOff")) & (ref > 0) & (before > 0)
    assert mask.sum() == json.loads((src/"geometry.json").read_text())["common_mask_voxels"]
    box = tuple(slice(*pair) for pair in geo["roi"])
    n = ref.shape[2]
    gaussian, box_only, _ = operators(n, a.shape[2])
    mid = box_only @ ndi.gaussian_filter1d(np.eye(n), .2*ratio[2], axis=0, mode="reflect")
    np.testing.assert_allclose(mid.sum(axis=1), 1, atol=1e-12)
    replay = correct(base, a, gaussian)
    np.testing.assert_allclose(replay, saved, atol=2e-6, rtol=0)
    volumes = {"Off": base, "DC-A": saved, "DC-M": correct(base, a, mid),
               "DC-B": correct(base, a, box_only)}
    prior = {r["condition"]: r for r in json.loads((src/"scores.json").read_text())
             if r["method"] == "Official"}
    rows = []
    for name, vol in volumes.items():
        scores = metrics(vol, ref, mask, box)
        if name in ("Off", "DC-A"):
            old = prior["Off" if name == "Off" else "DC"]
            for key in ("foreground_MAE", "ROI_MAE", "ROI_bias", "ROI_centered_RMSE"):
                np.testing.assert_allclose(scores[key], old[key], atol=1e-7)
        else:
            nib.save(nib.Nifti1Image(vol, target.affine), folder/(name+".nii.gz"))
        rows.append(dict(subject=subject, method=name, **scores))
        print(subject, name, *(round(v, 6) for v in scores.values()), flush=True)
    panel(folder, {**volumes, "Reference": ref}, geo)
    return rows, float(abs(replay-saved).max())


if __name__ == "__main__":
    plan = json.loads((OUT/"plan.json").read_text())
    review = json.loads(REVIEW.read_text())
    assert review["source"] == OUT.name
    DEST.mkdir(exist_ok=True)
    if (DEST/"summary.json").exists():
        raise FileExistsError("Completed ablation")
    rows, replay_errors = [], {}
    with zipfile.ZipFile(RAW/"leiden_v5.zip") as archive:
        for subject in ("sub-0047", "sub-0048"):
            cases, replay_errors[subject] = run(subject, archive, plan["series"][subject], review["cases"][subject])
            rows.extend(cases)
    write_csv(DEST/"scores.csv", rows)
    save(DEST/"summary.json", dict(source=OUT.name, script=digest(Path(__file__)), review=digest(REVIEW),
                                   ridge_ratio=RIDGE_RATIO, sigma_over_scale={"DC-A": .4, "DC-M": .2, "DC-B": 0},
                                   replay_max_abs=replay_errors, rows=len(rows)))
