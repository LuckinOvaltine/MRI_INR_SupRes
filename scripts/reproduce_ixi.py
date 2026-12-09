"""Offline paper audit and input bridges for the frozen IXI training scripts."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "data/runs"
SPLIT = ROOT / "data/processed/IXI/split_v1.csv"
LOCK = RUNS / "20261120T004934Z_sampling_seed137_followup/plan.json"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cohort():
    rows = read(ROOT / "configs/ixi-cohort.csv")
    ids = {row["subject"] for row in rows}
    require(len(rows) == len(ids) == 581, "Unexpected IXI cohort")
    pilot = {x["subject"] for x in rows if x["preprocessing_pilot"] == "1"}
    require(len(pilot) == 24, "Pilot membership changed")
    selected = {}
    for key, size, pool in [("training", 96, "train"), ("validation", 9, "val"), ("test", 57, "test")]:
        field = key + "_order"
        group = sorted((x for x in rows if x[field]), key=lambda x: int(x[field]))
        require(len(group) == size and all(int(x[field]) == i and x["pool"] == pool
                                           for i, x in enumerate(group, 1)), field)
        selected[key] = [x["subject"] for x in group]
    train = []
    for site in ("Guys", "HH", "IOP"):
        site_rows = [x for x in rows if x["site"] == site]
        n = round(len(site_rows) * 0.1)
        eligible = [x["subject"] for x in site_rows if x["subject"] not in pilot]
        eligible.sort(key=lambda q: hashlib.sha256(("ixi-v1:" + q).encode()).digest())
        for x in site_rows:
            q = x["subject"]
            expected = "val" if q in eligible[:n] else "test" if q in eligible[n:2*n] else "train"
            require(x["pool"] == expected, q)
        group = [x["subject"] for x in site_rows if x["pool"] == "train"]
        train.extend(sorted(group, key=lambda q: hashlib.sha256(("formal-v1:" + q).encode()).digest())[:32])
    require(train == selected["training"], "Training order changed")
    return rows, selected


def check():
    rows, _ = cohort()
    count = 0
    normalized = 0
    for line in (ROOT / "configs/checksums.txt").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if name.startswith(("scripts/", "test/")) or name.endswith("/ixi-cohort.csv"):
            path = ROOT / ("configs/ixi-cohort.csv" if name.endswith("/ixi-cohort.csv") else name)
            if digest(path) != expected:
                # The NAS snapshot used either CRLF throughout or a final CRLF only.
                data = path.read_bytes()
                require(data.endswith(b"\n") and b"\r" not in data, name)
                variants = (data.replace(b"\n", b"\r\n"), data[:-1] + b"\r\n")
                require(any(hashlib.sha256(x).hexdigest() == expected for x in variants), name)
                normalized += 1
            count += 1
    require(count == 29, "Empty code manifest")
    print(f"Verified {count} files ({normalized} after line-ending conversion) and {len(rows)} IXI assignments. No images or weights read.")


def prepare():
    rows, selected = cohort()
    expected = next(line.split()[0] for line in (ROOT / "configs/checksums.txt").read_text().splitlines()
                    if line.endswith("  data/processed/IXI/split_v1.csv"))
    require(digest(SPLIT) == expected, "IXI split differs from the paper")
    index = {x["subject"]: x for x in read(SPLIT)}
    require(all(index[x["subject"]]["split"] == x["pool"] and
                index[x["subject"]]["site"] == x["site"] for x in rows), "Cohort mismatch")
    val = [index[q] for q in selected["validation"]]
    if LOCK.exists():
        require(json.loads(LOCK.read_text())["validation"] == val, "Existing validation list differs")
    else:
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        with LOCK.open("x") as out:
            json.dump({"validation": val, "source": "configs/ixi-cohort.csv (validation only)"}, out, indent=2)
    print("Verified split and nine validation subjects for formal_e1.py")


def review():
    # E2 uses the same spatial x2 input and trilinear reference as E1.
    _, selected = cohort()
    parent = RUNS / "e1_formal_v1"
    records = []
    for method in ("cnn", "arssr"):
        plan = json.loads((parent / method / "plan.json").read_text())
        val = plan["val"]
        require([x["subject"] for x in val] == selected["validation"], "Validation mismatch")
        require([x["subject"] for x in plan["train"]] == selected["training"], "Training mismatch")
        history = json.loads((parent / method / "validation.json").read_text())
        require(len(history) == 6 and all([x["subject"] for x in h] == selected["validation"]
                                          for h in history), "Incomplete validation")
        best = min(history, key=lambda h: sum(x["foreground"] for x in h))
        records.extend(dict(x, method=method, site=v["site"]) for x, v in zip(best, val))
    interp = [x for x in read(RUNS / "e2_formal_v1/paired.csv")
              if x["method"] == "trilinear" and float(x["scale"]) == 2]
    require([x["subject"] for x in interp] == selected["validation"], "Interpolation mismatch")
    records.extend(dict(x, method="interp") for x in interp)
    fields = ["method", "subject", "site", "full", "foreground", "psnr"]
    require(all(math.isfinite(float(x[k])) for x in records for k in fields[3:]), "Nonfinite score")
    target = parent / "review/paired.csv"
    if target.exists():
        existing = read(target)
        require(len(existing) == len(records), "Existing table length differs")
        for x, y in zip(existing, records):
            require(all(x[k] == y[k] for k in fields[:3]) and
                    all(math.isclose(float(x[k]), float(y[k]), rel_tol=1e-5, abs_tol=1e-7)
                        for k in fields[3:]), "Existing validation table differs")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)
    print("Verified 27 validation rows for the E3 and held-out replay checks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = {"check": check, "prepare": prepare, "review": review}
    parser.add_argument("stage", choices=commands)
    commands[parser.parse_args().stage]()


if __name__ == "__main__":
    main()
