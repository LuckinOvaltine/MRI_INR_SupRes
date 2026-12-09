"""Frozen x2 image-domain consistency experiment on the fractional-study validation cases."""
import json
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy import ndimage
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cubic_x2 import (ArSSR, F, ROOT, RUNS, check_scores, digest, foreground,
                      inputs, metrics, plane_roi, plt, read, save)
from rdn_decoder_x2 import WEIGHT, reconstruct, write_csv

OUT = RUNS / "consistency_x2_v1"
PRIOR = RUNS / "fractional_d1_cubic_v2"
# One relative ridge strength for both operators, fixed before looking at outcomes.
RIDGE_RATIO = 0.25


def axis_matrix(n, domain):
    basis = np.eye(n)
    if domain == "D1":
        filtered = ndimage.gaussian_filter1d(basis, .8, axis=0, mode="reflect")
        return (filtered[::2] + filtered[1::2]) / 2
    return np.column_stack([ndimage.zoom(col, .5, order=3, mode="reflect", grid_mode=True)
                            for col in basis.T])


def apply_axes(volume, matrices):
    result = volume
    for axis, matrix in enumerate(matrices):
        lines = np.moveaxis(result, axis, -1)
        result = np.moveaxis(lines @ matrix.T, -1, axis)
    return result


def transpose(matrices):
    return [m.T for m in matrices]


@torch.inference_mode()
def main():
    if (OUT / "summary.json").exists():
        raise RuntimeError("Completed experiment")
    protocol = json.loads((PRIOR / "plan.json").read_text())
    assert digest(WEIGHT) == protocol["weights"]["HCP-RDN"]
    saved = read(PRIOR / "scores.csv")
    save(OUT / "plan.json", dict(prior=PRIOR.name, subjects=protocol["rows"], scale=2,
         split_hash=protocol["split"], weight=digest(WEIGHT), script=digest(Path(__file__)),
         ridge_relative_to_squared_operator_norm=RIDGE_RATIO, torch=str(torch.__version__),
         scipy=scipy.__version__, numpy=np.__version__, host=platform.node(), device="cpu"))
    model = ArSSR("RDN", 128, 4, 256).eval()
    model.load_state_dict(torch.load(WEIGHT, map_location="cpu", weights_only=True))
    rows = []
    for case in protocol["rows"]:
        subject = case["subject"]
        assert case["split"] == "val"
        d1, cubic, ref = inputs(case)
        mask = foreground(ref)
        for domain, lr in [("D1", d1), ("Cubic", cubic)]:
            matrices = [axis_matrix(n, domain) for n in ref.shape]
            replay = np.max(np.abs(apply_axes(ref, matrices) - lr))
            assert replay < 2e-6, (domain, replay)
            print(subject, domain, "operator replay passed", replay, flush=True)
            # Solve (AA^T + lambda I) in the separable LR eigensystem.
            factors = [np.linalg.eigh(m @ m.T) for m in matrices]
            vectors = [v for _, v in factors]
            spec = np.einsum("i,j,k->ijk", *(e for e, _ in factors))
            ridge = RIDGE_RATIO * spec.max()
            x = torch.from_numpy(lr.copy())[None, None]
            images = {"Trilinear": F.interpolate(x, size=ref.shape, mode="trilinear",
                                                  align_corners=False)[0, 0].numpy()}
            images.update(reconstruct(model, x, ref.shape, {"HCP-RDN": model.decoder}))
            panels = {}
            for name, baseline in images.items():
                residual = lr - apply_axes(baseline, matrices)
                coeff = apply_axes(residual, transpose(vectors)) / (spec + ridge)
                dual = apply_axes(coeff, vectors)
                delta = apply_axes(dual, transpose(matrices))
                corrected = (baseline + delta).astype(np.float32)
                remaining = lr - apply_axes(corrected, matrices)
                np.testing.assert_allclose(remaining, ridge * dual, atol=2e-6)
                for label, volume, err in [(name, baseline, residual),
                                           (name+" + DC", corrected, remaining)]:
                    scores = metrics(volume, ref, mask)
                    if label == name:
                        prior, = [r for r in saved if (r["subject"], r["domain"], r["method"],
                                  float(r["scale"])) == (subject, domain, name, 2)]
                        check_scores(scores, prior, scores)
                    rows.append(dict(subject=subject, domain=domain, method=label, **scores,
                                lr_rmse=float(np.sqrt(np.mean(err**2))), hr_replay_max=float(replay),
                                ridge=float(ridge)))
                    panels[label] = volume
            panels["HR"] = ref
            fig, axes = plt.subplots(2, 5, figsize=(13, 5), constrained_layout=True)
            for col, (label, volume) in enumerate(panels.items()):
                for ax, view in zip(axes[:, col], plane_roi(volume)):
                    ax.imshow(view, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                    ax.axis("off")
                axes[0, col].set_title(label)
            fig.suptitle(f"{subject} | {domain} x2")
            fig.savefig(OUT / f"{subject}_{domain}.png", dpi=150)
            plt.close(fig)
            write_csv(OUT / "scores.csv", rows)
            print("Completed", subject, domain, flush=True)
    assert len(rows) == 24
    save(OUT / "summary.json", dict(subjects=3, paired_conditions=6, scores=len(rows)))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    main()
