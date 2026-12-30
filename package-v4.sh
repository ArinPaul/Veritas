#!/bin/bash
set -euo pipefail
dest=bundle-v4
mkdir -p "$dest/data" "$dest/models" "$dest/runs/v4"
cp data/corpus.jsonl data/*.npy "$dest/data/"
cp -R models/1110a* models/233902* models/6f5cf0* "$dest/models/"
cp runs/v4/{*.json,model.safetensors} "$dest/runs/v4/"
chmod -R a+rX "$dest"
