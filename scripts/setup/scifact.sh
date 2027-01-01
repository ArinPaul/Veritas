#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p data
curl -fsSL --retry 3 https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz -o data/archive.tar.gz
echo "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be  data/archive.tar.gz" | shasum -a 256 -c -
tar xzf data/archive.tar.gz data/corpus.jsonl data/claims_train.jsonl data/claims_dev.jsonl
