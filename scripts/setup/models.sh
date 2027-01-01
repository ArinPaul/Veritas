#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
fetch_model() {
  mkdir -p "models/$1"
  for file in config.json special_tokens_map.json tokenizer_config.json tokenizer.json model.safetensors; do
    target="models/$1/$file"
    if [ ! -s "$target" ]; then
      curl -fsSL --retry 2 "https://huggingface.co/$2/resolve/$1/$file" -o "$target.part"
      mv "$target.part" "$target"
    fi
  done
}
fetch_model 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 sentence-transformers/all-MiniLM-L6-v2
fetch_model 233902d25c440f23af6f7d6e94d2946bac0bee0a cross-encoder/ms-marco-MiniLM-L-6-v2
fetch_model b95119ce93d3e065de6214e38cd4a97b0f2f2c6d cross-encoder/nli-MiniLM2-L6-H768
