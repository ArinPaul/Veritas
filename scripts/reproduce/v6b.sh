#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src:$PWD/experiments"
if [[ -e runs/v6b || ! -f runs/v6/dev.jsonl ]]; then
    echo "Requires v6 and an unused runs/v6b directory." >&2
    exit 1
fi
python experiments/cache_v6b.py
python experiments/train_v6b.py
python experiments/audit.py runs/v6b
python experiments/review_v6b.py
RUN=runs/v6b INTEGRATION=1 python -m unittest -v
