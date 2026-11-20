#!/usr/bin/env bash
set -eu
project_root=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd -- "$project_root"
case "${1:-status}" in
  status)
    hostname
    nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv
    df -h .
    ;;
  pilot)
    : "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to one available GPU index}"
    [[ "$CUDA_VISIBLE_DEVICES" =~ ^[0-6]$ ]] || exit 2
    shift
    export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$project_root/data/cache/mpl"
    export PYTHONPATH="$project_root/data/cache/python39-nib"
    exec "${MRI_PYTHON:-$HOME/miniconda3/envs/DEEPL/bin/python}" scripts/pilot_sr.py "$@"
    ;;
  *) echo 'Usage: bash scripts/run4090.sh status | pilot --case IXI...nii.gz' >&2; exit 2 ;;
esac
