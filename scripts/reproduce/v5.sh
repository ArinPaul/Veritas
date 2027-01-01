#!/usr/bin/env bash
# Run after scripts/reproduce/v4.sh. The v4 weights, predictions and frozen feature caches stay intact.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src:$PWD/experiments"
if [[ -e runs/v5 || ! -f runs/v4/dev.jsonl ]]; then
    echo "Requires an existing v4 run and no existing runs/v5 directory." >&2
    exit 1
fi
python experiments/cache_v5.py
python experiments/cache_paper.py
python experiments/train_v5.py
python experiments/audit.py runs/v5
RUN=runs/v5 INTEGRATION=1 python -m unittest -v
