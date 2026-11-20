#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
rev=7e10fe0117efda7091d7ecda45c34a7202439642
url=https://raw.githubusercontent.com/iwuqing/ArSSR/$rev
mkdir -p third_party/ArSSR data/weights/ArSSR
for name in model.py decoder.py encoder.py train.py test.py utils.py data.py data_bulid.py Readme.md pre_trained_models/ArSSR_ResCNN.pkl; do
    target=third_party/ArSSR/$name
    if [[ $name == *.pkl ]]; then target=data/weights/ArSSR/ArSSR_ResCNN.pkl; fi
    if [[ ! -f $target ]]; then
        curl -fLsS --retry 2 "$url/$name" -o "$target.partial"
        mv "$target.partial" "$target"
    fi
done
echo '640efd5f7345d82b7bce29d772a0c976b0c8a642966fdc7c5b52eb9a9e4beecb  data/weights/ArSSR/ArSSR_ResCNN.pkl' | sha256sum -c -
