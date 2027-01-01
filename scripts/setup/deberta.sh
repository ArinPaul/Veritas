#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
rev=6f5cf0a2b59cabb106aca4c287eed12e357e90eb
mkdir -p "models/$rev"
for file in config.json tokenizer_config.json tokenizer.json special_tokens_map.json added_tokens.json model.safetensors; do
  dest="models/$rev/$file"
  if [ ! -s "$dest" ]; then
    curl --retry 3 -fsSL "https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli/resolve/$rev/$file" -o "$dest.part"
    mv "$dest.part" "$dest"
  fi
done
