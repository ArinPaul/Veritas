#!/usr/bin/env bash
# Stage inference assets separately from the source image.
set -euo pipefail
cd "$(dirname "$0")/.."

version=${1:-}
dest="bundle-$version"
models=(models/1110a* models/233902*)
run="runs/$version"
case "$version" in
    v1) dest=bundle ;;
    v2) models+=(models/b95119*) ;;
    v4|v5|v5b|v6|v6b) models+=(models/6f5cf0*) ;;
    *) echo "Usage: bash scripts/package.sh {v1|v2|v4|v5|v5b|v6|v6b}" >&2; exit 1 ;;
esac

mkdir -p "$dest/data" "$dest/models" "$dest/$run"
cp data/corpus.jsonl data/*.npy "$dest/data/"
cp -R "${models[@]}" "$dest/models/"
case "$version" in
    v1|v2) cp "$run"/{*.json,model.safetensors,*.txt} "$dest/$run/" ;;
    v4) cp "$run"/{*.json,model.safetensors} "$dest/$run/" ;;
    *) cp "$run"/{*.json,*.safetensors} "$dest/$run/" ;;
esac
chmod -R a+rX "$dest"
