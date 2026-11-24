#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
out=data/runs/cubic_x2_matched_v1
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || { echo "Run already active"; exit 2; }
[[ ! -e "$out/paired.csv" ]] || { echo "Run already complete"; exit 2; }
export PYTHONPATH="$PWD/data/cache/python39-nib" PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$PWD/data/cache/mpl" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
if [[ -e "$out/plan.json" && "${1:-}" != --resume ]]; then
    echo "Existing plan: use --resume"
    exit 2
fi
rm -f "$out/exit.code"
trap 'echo "$?" > "$out/exit.code"' EXIT
"${MRI_PYTHON:-$HOME/miniconda3/envs/DEEPL/bin/python}" -u scripts/cubic_x2.py "$@" >> "$out/run.log" 2>&1
