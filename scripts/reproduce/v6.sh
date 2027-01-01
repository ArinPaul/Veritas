#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src:$PWD/experiments"
if [[ -e runs/v6 || ! -f runs/v5b/dev.jsonl ]]; then
    echo "Requires v5B and an unused runs/v6 directory." >&2
    exit 1
fi
python experiments/cache_v6.py
python experiments/train_v6.py
python experiments/audit.py runs/v6
RUN=runs/v6 INTEGRATION=1 python -m unittest -v
