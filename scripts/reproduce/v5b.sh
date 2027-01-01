#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src:$PWD/experiments"
if [[ -e runs/v5b || ! -f runs/v5/dev.jsonl ]]; then
    echo "Requires v5 and an unused runs/v5b directory." >&2
    exit 1
fi
python experiments/cache_v5b.py
python experiments/train_v5b.py
python experiments/audit.py runs/v5b
python experiments/ablate_v5b.py
RUN=runs/v5b INTEGRATION=1 python -m unittest -v
