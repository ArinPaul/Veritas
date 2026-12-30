#!/bin/bash
# Stage read-only, non-secret inference assets separately from the source image.
set -euo pipefail
dest="bundle"
mkdir -p "$dest/data" "$dest/models" "$dest/runs/v1"
cp data/corpus.jsonl data/*.npy "$dest/data/"
cp -R models/1110a* models/233902* "$dest/models/"
cp runs/v1/{*.json,model.safetensors,*.txt} "$dest/runs/v1/"
chmod -R a+rX "$dest"
