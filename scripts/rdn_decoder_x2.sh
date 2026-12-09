#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
out=data/runs/rdn_decoder_x2_v1
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || { echo "Already active"; exit 2; }
[[ ! -e "$out/summary.json" ]] || { echo "Already complete"; exit 2; }
rm -f "$out/exit.code"
trap 'echo "$?" > "$out/exit.code"' EXIT
export PYTHONPATH="$PWD/data/cache/python39-nib" PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$PWD/data/cache/mpl" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
entry=scripts/rdn_decoder_x2.py
if [[ -n "${MRI_GPU:-}" ]]; then
    entry=scripts/rdn_selected_gpu.py
fi
"${MRI_PYTHON:-$HOME/miniconda3/envs/DEEPL/bin/python}" -u "$entry" >> "$out/run.log" 2>&1
