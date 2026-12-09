#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=data/runs/leiden_confirm_v1
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || exit 2
[[ ! -e "$out/summary.json" ]] || exit 2
exec >>"$out/run.log" 2>&1
trap 'echo "$?" > "$out/exit.code"' EXIT
echo waiting > "$out/exit.code"
date -Is
hostname
df -h "$out"
cores=$(nproc)
while ! awk -v n="$cores" '{exit !($1 < n-8)}' /proc/loadavg ||
      ! awk '/MemAvailable/ {exit !($2 > 50331648)}' /proc/meminfo; do
    echo "$(date -Is) Waiting for CPU capacity"
    sleep 90
done
export PYTHONPATH="$PWD/data/cache/python39-nib:$PWD/data/cache/author_cli_deps:$PWD/scripts"
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$PWD/data/cache/mpl"
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=8
echo running > "$out/exit.code"
nice -n 10 "$HOME/miniconda3/envs/DEEPL/bin/python" -u test/leiden_confirm.py
date -Is
