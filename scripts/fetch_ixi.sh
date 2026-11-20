#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
store=data/cache/ixi
mkdir -p "$store"
exec 9>"$store/t1-download.lock"
flock -n 9 || { echo 'IXI preparation is already running.' >&2; exit 1; }
url=https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-T1.tar
if [[ ! -e "$store/IXI-T1.tar" ]]; then
    partial="$store/IXI-T1.tar.part"
    if [[ ! -e "$partial" && -f "$store/t1-prefix.tar.part" ]]; then cp "$store/t1-prefix.tar.part" "$partial"; fi
    curl --fail --silent --show-error --location --continue-at - --retry 2 --connect-timeout 15 --speed-time 120 --speed-limit 1024 -o "$partial" "$url"
    [[ $(stat -c %s "$partial") == 4840816640 ]]
    mv "$partial" "$store/IXI-T1.tar"
fi
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/data/cache/python39-nib" "${MRI_PYTHON:-$HOME/miniconda3/envs/DEEPL/bin/python}" scripts/prepare_ixi.py
