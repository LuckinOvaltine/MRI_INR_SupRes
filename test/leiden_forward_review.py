"""Compare three forward models against acquired Leiden 3T LR on the frozen v1 grid."""
import json
import zipfile
from pathlib import Path

import numpy as np
from scipy import fft

from leiden_native_dc import OUT, RAW, RUNS, digest, head_mask, image, layer_operator, nib, plt, save


DEST = RUNS / "leiden_forward_review_v1"
REVIEW = RUNS / "leiden_resolution_review_v1" / "review.json"
NAMES = ("A Gaussian + box", "B Box", "C Fourier")


def operators(n, m):
    gaussian, _, _ = layer_operator(m, n)
    edges = np.linspace(0, n, m+1)
    cells = np.arange(n)
    overlap = np.minimum(edges[1:, None], cells+1) - np.maximum(edges[:-1, None], cells)
    box = np.maximum(overlap, 0) * m/n
    # Real Fourier projection at LR cell centers, retaining both signs of each frequency.
    assert m % 2 == 1 and m < n
    u = (np.arange(m)+.5)/m
    v = (cells+.5)/n
    modes = np.arange(1, m//2+1)
    phase = 2*np.pi*(u[:, None]-v)[..., None]*modes
    fourier = (1+2*np.cos(phase).sum(axis=-1))/n
    for matrix in (gaussian, box, fourier):
        np.testing.assert_allclose(matrix.sum(1), 1, atol=1e-10)
        np.testing.assert_allclose(matrix, matrix[::-1, ::-1], atol=1e-10)
    np.testing.assert_allclose(box @ cells, (u*n-.5), atol=.05)
    np.testing.assert_allclose(fourier @ np.sin(6*np.pi*v), np.sin(6*np.pi*u), atol=1e-10)
    np.testing.assert_allclose(fourier @ np.cos(2*np.pi*(m//2+1)*v), 0, atol=1e-10)
    return gaussian, box, fourier


def bandlimit(volume, spacing):
    # Nominal 1.5 mm in-plane acquisition bandwidth, periodic magnitude-image approximation.
    coeff = fft.fftn(volume, axes=(0, 1))
    for axis in (0, 1):
        freq = fft.fftfreq(volume.shape[axis], d=spacing[axis])
        coeff.swapaxes(0, axis)[abs(freq) > 1/3] = 0
    return fft.ifftn(coeff, axes=(0, 1)).real


def score(pred, actual, mask):
    diff = (pred-actual)[mask]
    result = dict(count=int(mask.sum()), mae=float(abs(diff).mean()), bias=float(diff.mean()),
                  centered_rmse=float(diff.std()), ncc=float(np.corrcoef(pred[mask], actual[mask])[0, 1]))
    for axis, label in enumerate(("left_right", "anterior_posterior", "through")):
        inside = mask.swapaxes(0, axis)
        valid = inside[1:] & inside[:-1]
        p, a = [np.diff(x.swapaxes(0, axis), axis=0)[valid] for x in (pred, actual)]
        result[label] = dict(ratio=float(abs(p).mean()/abs(a).mean()),
                             corr=float(np.corrcoef(p, a)[0, 1]), mae=float(abs(p-a).mean()))
    return result


def figure(folder, geo, actual, predictions, spacing, mask):
    x, k = geo["sagittal"], geo["axial_lr"]
    window = geo["window"]
    limit = .2*(window[1]-window[0])
    fig, axes = plt.subplots(4, 4, figsize=(13, 12), constrained_layout=True)
    for col, (name, vol) in enumerate([("Acquired LR", actual), *predictions.items()]):
        axes[0, col].set_title(name, fontsize=14)
        for row, axis, idx in [(0, 0, x), (2, 2, k)]:
            aspect = spacing[2]/spacing[1] if axis == 0 else 1
            ax, err = axes[row:row+2, col]
            ax.imshow(vol.take(idx, axis).T, origin="lower", cmap="gray", aspect=aspect,
                      vmin=window[0], vmax=window[1], interpolation="nearest")
            ax.axis("off")
            if col:
                pixels = err.imshow((vol-actual).take(idx, axis).T, origin="lower", cmap="RdBu_r",
                                    aspect=aspect, vmin=-limit, vmax=limit, interpolation="nearest")
                err.axis("off")
            elif axis == 0:
                y = sum(geo["roi"][1])//2
                z = np.arange(actual.shape[2])*spacing[2]
                ax.axvline(y, color="#37bcce", lw=1)
                for key, data in [("LR", actual), *predictions.items()]:
                    err.plot(z, data[x, y], label=key.split()[0], lw=1.5)
                err.set(xlabel="Through-plane position (mm)", ylabel="Intensity")
                err.legend(ncol=2, fontsize=8)
            else:
                err.imshow(mask[:, :, k].T, cmap="gray", origin="lower", interpolation="nearest")
                err.set_title("Shared evaluation mask")
                err.axis("off")
    fig.colorbar(pixels, ax=axes[:, 1:], shrink=.45, label="Predicted minus acquired LR", extend="both")
    fig.suptitle(folder.name + "  |  Sagittal and axial views", fontsize=16)
    fig.savefig(folder / "forward.png", dpi=150)
    plt.close(fig)


def review(subject, geo, archive, member):
    src = OUT / subject
    lr = image(archive, member)
    actual = lr.get_fdata(dtype=np.float32)
    actual = (actual-actual.min())/np.ptp(actual)
    ref = nib.load(src / "Reference.nii.gz")
    hr = ref.get_fdata(dtype=np.float32)
    ratio = np.array(hr.shape)/actual.shape
    grid = np.diag([*ratio, 1.])
    grid[:3, 3] = (ratio-1)/2
    np.testing.assert_allclose(ref.affine @ grid, lr.affine, atol=2e-5)
    np.testing.assert_allclose(ratio[:2], 1)
    spacing = nib.affines.voxel_sizes(lr.affine)
    np.testing.assert_allclose(spacing, [1.375, 1.375, 5], atol=1e-5)
    a, b, c = operators(hr.shape[2], actual.shape[2])
    tri = nib.load(src / "TrilinearOff.nii.gz").get_fdata(dtype=np.float32)
    previous = json.loads((src / "scores.json").read_text())
    baseline = next(r for r in previous if r["method"] == "Trilinear" and r["condition"] == "Off")
    np.testing.assert_allclose(np.mean((tri @ a.T-actual)**2)**.5, baseline["lr_RMSE"], atol=1e-7)
    predictions = dict(zip(NAMES, (hr @ a.T, hr @ b.T, bandlimit(hr @ c.T, spacing))))
    # Require positive reference support throughout the local slab and adjacent slabs.
    support = (hr > 0).astype(float) @ b.T > .99999
    mask = head_mask(actual) & support
    mask[:, :, 1:-1] &= support[:, :, :-2] & support[:, :, 2:]
    mask[:, :, [0, -1]] = False
    roi = np.ones_like(mask)
    for axis, (lo, hi) in enumerate(geo["roi"]):
        centers = (np.arange(actual.shape[axis])+.5)*ratio[axis]
        roi.swapaxes(0, axis)[(centers < lo) | (centers >= hi)] = False
    roi &= mask
    assert roi.sum() > 100 and mask.sum() > 10000
    folder = DEST / subject
    folder.mkdir(exist_ok=True)
    figure(folder, geo, actual, predictions, spacing, mask)
    result = {}
    for region, valid in (("head", mask), ("roi", roi)):
        result[region] = {name: score(vol, actual, valid) for name, vol in predictions.items()}
        for name, row in result[region].items():
            print(subject, region, name[0], row["count"],
                  *(round(row[key], 5) for key in ("mae", "bias", "centered_rmse", "ncc")),
                  *(round(v, 5) for v in row["through"].values()), flush=True)
    return dict(reference=digest(src / "Reference.nii.gz"), scores=result)


if __name__ == "__main__":
    plan = json.loads((OUT / "plan.json").read_text())
    prior = json.loads(REVIEW.read_text())
    assert prior["source"] == OUT.name
    DEST.mkdir(exist_ok=True)
    if (DEST / "review.json").exists():
        raise FileExistsError("Completed forward review")
    with zipfile.ZipFile(RAW / "leiden_v5.zip") as archive:
        cases = {s: review(s, prior["cases"][s], archive, plan["series"][s]["acq-lowres"])
                 for s in ("sub-0047", "sub-0048")}
    save(DEST / "review.json", dict(source=OUT.name, previous=digest(REVIEW),
                                    script=digest(Path(__file__)), cases=cases))
