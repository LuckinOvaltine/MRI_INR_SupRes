#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CUDA_VISIBLE_DEVICES:?Select an available GPU}"
export PYTHONPATH="$PWD/data/cache/python39-nib" PYTHONDONTWRITEBYTECODE=1
exec "${MRI_PYTHON:-$HOME/miniconda3/envs/DEEPL/bin/python}" -u scripts/formal_e1.py "$@"
