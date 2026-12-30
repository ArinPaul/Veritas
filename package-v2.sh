#!/bin/bash
set -euo pipefail
dest=bundle-v2
mkdir -p "$dest/data" "$dest/models" "$dest/runs/v2"
cp data/corpus.jsonl data/*.npy "$dest/data/"
cp -R models/1110a* models/233902* models/b95119* "$dest/models/"
cp runs/v2/{*.json,model.safetensors,*.txt} "$dest/runs/v2/"
chmod -R a+rX "$dest"
