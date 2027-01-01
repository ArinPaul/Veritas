#!/bin/bash
set -euo pipefail
version=${1:-v5}
case "$version" in
    v5|v5b|v6|v6b) ;;
    *) echo "Expected v5, v5b, v6 or v6b" >&2; exit 1 ;;
esac
dest=bundle-$version
mkdir -p "$dest/data" "$dest/models" "$dest/runs/$version"
cp data/corpus.jsonl data/*.npy "$dest/data/"
cp -R models/1110a* models/233902* models/6f5cf0* "$dest/models/"
cp runs/$version/{*.json,*.safetensors} "$dest/runs/$version/"
chmod -R a+rX "$dest"
