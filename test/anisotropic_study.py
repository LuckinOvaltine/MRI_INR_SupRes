"""A0 scale ladder, paired A1/A2 decoder updates and fixed-endpoint evaluation."""
import copy
import json
from pathlib import Path
import platform
import secrets
import time
import zipfile

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.patches import Rectangle

from leiden_native_dc import RAW, OUT as LEIDEN, head_mask, image, nib, plt, save, write_csv
from leiden_dc_ablation import metrics
from rdn_decoder_x2 import ArSSR, E1, ROOT, RUNS, SCREEN, WEIGHT, UpdateGuard, atomic_save, digest, read
from anisotropic_arssr import GeometryDecoder, degrade, encode, infer, ixi_reference, patch, sample_features


OUT = RUNS/"anisotropic_arssr_v1"
SCALES = {"x2": 2., "x2p5": 2.5, "x3": 3., "x3p64": 5/1.375}
NATIVE = ["sub-0047", "sub-0048"]
AXES = [(2,), (0,), (1,), (2,), (0, 2), (1, 2), (0, 1), (2,)]
TRAIN_SCALES = ["x2", "x3", "x3p64"]


def manifest():
    prior = json.loads((E1/"plan.json").read_text())
    split = ROOT/"data/processed/IXI/split_v1.csv"
    assert digest(split) == prior["split"]
    members = {r["subject"]: r for r in read(split)}
    for key, count in [("train", 96), ("val", 9)]:
        rows = prior[key]
        assert len({r["subject"] for r in rows}) == count
        assert all(r == members[r["subject"]] and r["split"] == key for r in rows)
    assert digest(WEIGHT) == json.loads((SCREEN/"plan.json").read_text())["weight"]
    paths = [Path(__file__), ROOT/"scripts/anisotropic_arssr.py", ROOT/"third_party/ArSSR/decoder.py",
             ROOT/"third_party/ArSSR/encoder.py", ROOT/"scripts/compare_fractional_scales.py",
             ROOT/"test/leiden_dc_ablation.py", ROOT/"test/leiden_native_dc.py",
             ROOT/"scripts/anisotropic_study.sh", LEIDEN/"plan.json"]
    plan = dict(train=prior["train"], val=prior["val"], native=NATIVE, split=prior["split"],
                seed=42, scales=SCALES, training=TRAIN_SCALES, axes_LAS=AXES, epochs=6, patches=8,
                lr=1e-5, queries=2048, weight=digest(WEIGHT), code={p.name: digest(p) for p in paths},
                endpoint=4608, degradation="centered cell integration, shared LR min-max",
                grid="IXI centered 1.375 mm LAS, Leiden original registered target",
                torch=str(torch.__version__), numpy=np.__version__, host=platform.node())
    path = OUT/"plan.json"
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(json.dumps(plan))
    else:
        save(path, plan)
    return prior


def reference(row):
    if row["subject"] in NATIVE:
        img = nib.load(LEIDEN/row["subject"]/"Reference.nii.gz")
        return img.get_fdata(dtype=np.float32), img.affine
    return ixi_reference(ROOT/"data"/row["path_relative_to_data"])


def normalize(low):
    gain, offset = np.ptp(low), low.min()
    assert gain > 0 and np.isfinite(gain)
    return (low-offset)/gain, gain, offset


def panel(path, volumes, labels, box, title, window):
    x = (box[0].start+box[0].stop)//2
    y, z = box[1:]
    lateral = 56 if path.parent.name in NATIVE else round(.35*volumes["Reference"].shape[0])
    fig, axes = plt.subplots(5, len(labels), figsize=(3.6*len(labels), 14), constrained_layout=True)
    for col, (name, key) in enumerate(labels.items()):
        v = volumes[key]
        views = (v[x], v[x, y, z], v[lateral, y, z], v[:, (y.start+y.stop)//2, :],
                 v[:, :, (z.start+z.stop)//2])
        for ax, view in zip(axes[:, col], views):
            ax.imshow(view.T, cmap="gray", origin="lower", interpolation="nearest",
                      vmin=window[0], vmax=window[1])
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        axes[0, col].add_patch(Rectangle((y.start-.5, z.start-.5), y.stop-y.start,
                                         z.stop-z.start, fill=False, ec="#40c8cb"))
        axes[0, col].set_title(name, fontsize=14)
    for ax, label in zip(axes[:, 0], [f"Sagittal x={x}", "Zoom", f"Lateral x={lateral}", "Coronal", "Axial"]):
        ax.set_ylabel(label, fontsize=13)
    fig.suptitle(title, fontsize=15)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate(row, stage, encoder, decoders, device, key):
    subject = row["subject"]
    folder = OUT/stage/subject
    folder.mkdir(parents=True, exist_ok=True)
    raw, affine = reference(row)
    # Native scan uses the previous intensity calibration and mask. Synthetic scores
    # share reference units across scales. Only LR statistics enter the network.
    ref = normalize(raw)[0]
    mask = head_mask(ref)
    window = np.percentile(ref[mask], [1, 99])
    lo, hi = np.array(np.where(mask)).min(1), np.array(np.where(mask)).max(1)
    box = tuple(slice(int(a+u*(b-a)), int(a+v*(b-a))) for a,b,u,v in
                zip(lo, hi, (.24,.18,.50), (.76,.82,.91)))
    cases = list(SCALES)
    if subject in NATIVE:
        ref = raw
        tri = nib.load(LEIDEN/subject/"TrilinearOff.nii.gz").get_fdata(dtype=np.float32)
        mask = head_mask(tri) & (ref > 0)
        box = np.s_[40:120, 40:120, 70:100]
        window = json.loads((LEIDEN/subject/"geometry.json").read_text())["window"]
        cases.append("native")
    records = []
    for tag in cases:
        marker = folder/(tag+".json")
        if marker.exists():
            records.extend(json.loads(marker.read_text()))
            continue
        if tag == "native":
            files = json.loads((LEIDEN/"plan.json").read_text())["series"][subject]
            with zipfile.ZipFile(RAW/"leiden_v5.zip") as archive:
                lr = image(archive, files["acq-lowres"])
                low = normalize(lr.get_fdata(dtype=np.float32))[0]
                ratio = np.array(low.shape)/ref.shape
                grid = np.diag([*ratio, 1.])
                grid[:3, 3] = (ratio-1)/2
                np.testing.assert_allclose(lr.affine @ grid, affine, atol=2e-5)
            gain, offset = 1., 0.
        else:
            low, gain, offset = normalize(degrade(ref, (2,), SCALES[tag]))
        start = time.monotonic()
        baseline = F.interpolate(torch.from_numpy(low.T)[None,None], size=ref.shape[::-1],
                                 mode="trilinear", align_corners=False)[0,0].numpy().T
        if tag == "native":
            np.testing.assert_allclose(baseline, tri, atol=2e-6)
        volumes = {"Trilinear": baseline*gain+offset, "Reference": ref}
        for name, v in infer(encoder, decoders, low, ref.shape, device).items():
            assert np.isfinite(v).all()
            volumes[name] = v*gain+offset
        if stage == "A0":
            if tag == "native":
                old = nib.load(LEIDEN/subject/"OfficialOff.nii.gz").get_fdata(dtype=np.float32)
                np.testing.assert_allclose(volumes["Official"], old, atol=5e-5, rtol=0)
            labels = {"Trilinear": "Trilinear", "Official": "Official"}
        else:
            volumes["Official"] = np.load(OUT/"A0"/subject/(tag+"_Official.npy"))
            labels = {"Trilinear": "Trilinear", **key}
        labels["Reference"] = "Reference"
        for name in decoders:
            if stage == "A0":
                np.save(folder/(tag+"_Official.npy"), volumes[name])
            elif tag == "native":
                nib.save(nib.Nifti1Image(volumes[name], affine), folder/(name+".nii.gz"))
        scale = ref.shape[2]/low.shape[2]
        panel(folder/(tag+".png"), volumes, labels, box, f"{subject}  |  {tag}  |  SI scale {scale:.3f}", window)
        scores = [dict(subject=subject, input=tag, scale=scale, method=k, **metrics(v, ref, mask, box))
                  for k,v in volumes.items() if k != "Reference"]
        for r in scores:
            assert np.isfinite(r["SI_corr"])
        save(marker, scores)
        records.extend(scores)
        print(stage, subject, tag, "seconds", round(time.monotonic()-start, 1), flush=True)
    return records


def train(net, rows, device, epochs=6, smoke=False):
    heads = {"A1": copy.deepcopy(net.decoder), "A2": GeometryDecoder(net.decoder).to(device)}
    for head in heads.values():
        head.requires_grad_(True)
    opts = {k: torch.optim.Adam(v.parameters(), lr=1e-5) for k,v in heads.items()}
    guards = {k: UpdateGuard() for k in heads}
    checkpoint = OUT/"paired.pt"
    start = 0
    if checkpoint.exists() and not smoke:
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        start = saved["epoch"]
        for k in heads:
            heads[k].load_state_dict(saved[k])
            opts[k].load_state_dict(saved[k+"_opt"])
    for epoch in range(start, epochs):
        rng = np.random.default_rng(4300+epoch)
        losses = []
        for i, index in enumerate(rng.permutation(len(rows))):
            ref, _ = reference(rows[index])
            # All 24 axis/scale slots occur four times per epoch.
            axes = AXES[(i//3+epoch)%len(AXES)]
            tag = TRAIN_SCALES[(i+epoch)%3]
            low, gain, offset = normalize(degrade(ref, axes, SCALES[tag]))
            target = (ref-offset)/gain
            threshold = .1*np.percentile(low[low>0], 99)
            for j in range(8):
                crop, idx, y, origin = patch(low, target, rng, threshold, j%4==0, device)
                with torch.no_grad():
                    features = encode(net.encoder, crop, device)
                    q, g = sample_features(features, idx, features.new_tensor(ref.shape[::-1]),
                                           features.new_tensor(low.shape[::-1]), origin)
                if epoch == i == j == 0:
                    with torch.no_grad():
                        original = net.decoder(q)
                        torch.testing.assert_close(heads["A2"](q, g), original, atol=1e-6, rtol=0)
                        torch.testing.assert_close(heads["A1"](q), original)
                values = []
                for k, head in heads.items():
                    opts[k].zero_grad(set_to_none=True)
                    pred = head(q, g) if k == "A2" else head(q)
                    loss = F.l1_loss(pred.flatten(), y)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(head.parameters(), float("inf"), error_if_nonfinite=True)
                    guards[k].step(opts[k])
                    values.append(loss.item())
                losses.append(values)
                if smoke and j == 2:
                    assert heads["A2"].geometry.weight.abs().max() > 0
                    print("Paired smoke passed", rows[index]["subject"], losses, flush=True)
                    return
            if (i+1)%12 == 0:
                print("A1/A2 epoch", epoch+1, "cases", i+1, "L1", np.mean(losses, axis=0), flush=True)
        state = dict(epoch=epoch+1)
        for k, head in heads.items():
            assert all(int(v["step"]) == (epoch+1)*len(rows)*8 for v in opts[k].state.values())
            state[k] = head.state_dict()
            state[k+"_opt"] = opts[k].state_dict()
        atomic_save(state, checkpoint)
    return heads


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/"summary.json").exists():
        raise FileExistsError("Study already complete")
    prior = manifest()
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = ArSSR("RDN", 128, 4, 256)
    net.load_state_dict(torch.load(WEIGHT, map_location="cpu", weights_only=True))
    net.eval().requires_grad_(False).to(device)
    net.encoder.to(memory_format=torch.channels_last_3d)
    print("Device", device, "threads", torch.get_num_threads(), flush=True)
    train(net, prior["train"][:1], device, smoke=True)
    rows = sorted(prior["val"], key=lambda r: r["subject"] not in ("IXI484","IXI491","IXI307"))
    rows = [dict(subject=s) for s in NATIVE] + rows
    for stage in ("A0", "paired"):
        if stage == "A0":
            heads = {"Official": net.decoder}
            keys = {r["subject"]: {} for r in rows}
        else:
            heads = train(net, prior["train"], device)
            keyfile = OUT/"review_key.json"
            if not keyfile.exists():
                rng = secrets.SystemRandom()
                save(keyfile, {r["subject"]: dict(zip("ABC", rng.sample(["Official","A1","A2"],3))) for r in rows})
            keys = json.loads(keyfile.read_text())
        records = []
        for row in rows:
            records.extend(evaluate(row, stage, net.encoder, heads, device, keys[row["subject"]]))
            write_csv(OUT/(stage+".csv"), records)
        assert len(records) == 46*(2 if stage == "A0" else 4)
        print(stage, "complete", len(records), flush=True)
    if not (OUT/"reader.csv").exists():
        write_csv(OUT/"reader.csv", [dict(subject=r["subject"], input=r["input"], preferred="",
                                        sulci="", artifacts="", notes="") for r in records if r["method"]=="A1"])
    save(OUT/"summary.json", dict(steps_per_arm=4608, conditions=46, paired_rows=len(records),
                                 checkpoint=digest(OUT/"paired.pt"), reader="pending"))


if __name__ == "__main__":
    main()
