#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=data/runs/anisotropic_arssr_v1
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || exit 2
[[ ! -e "$out/summary.json" ]] || exit 2
exec >>"$out/run.log" 2>&1
trap 'echo "$?" > "$out/exit.code"' EXIT
echo waiting > "$out/exit.code"
date -Is
hostname
git rev-parse HEAD || true
df -h "$out"
export PYTHONPATH="$PWD/data/cache/python39-nib:$PWD/data/cache/author_cli_deps:$PWD/scripts"
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$PWD/data/cache/mpl"
python="$HOME/miniconda3/envs/DEEPL/bin/python"
[[ -x "$python" && -r data/runs/leiden_native_dc_v1/plan.json ]]
cores=$(nproc)
idle() {
    local row uuid free util pids
    row=$(nvidia-smi -i "$1" --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits 2>/dev/null) || return 1
    IFS=, read -r uuid free util <<< "$row"
    [[ $uuid == GPU-* && $free =~ ^[[:space:]]*[0-9]+$ && $util =~ ^[[:space:]]*[0-9]+$ ]] || return 1
    (( free >= 22000 && util <= 5 )) || return 1
    pids=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader 2>/dev/null) || return 1
    [[ -z $pids ]] || return 1
    echo "$uuid"
}
while true; do
    for index in {0..7}; do
        if uuid=$(idle "$index"); then
            sleep 3
            if again=$(idle "$index") && [[ $again == "$uuid" ]]; then
                export CUDA_VISIBLE_DEVICES="$uuid"
                break 2
            fi
        fi
    done
    if awk -v n="$cores" '{exit !($1 < n-8)}' /proc/loadavg &&
       awk '/MemAvailable/ {exit !($2 > 50331648)}' /proc/meminfo; then
        export CUDA_VISIBLE_DEVICES=-1
        break
    fi
    echo "$(date -Is) Waiting for idle GPU or CPU capacity"
    sleep 90
done
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=8
echo running > "$out/exit.code"
echo "$(date -Is) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nice -n 10 "$python" -u test/anisotropic_study.py
date -Is
