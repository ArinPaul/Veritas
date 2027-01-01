#!/usr/bin/env bash
# Run in a fresh checkout with the project virtual environment active.
set -euo pipefail
cd "$(dirname "$0")/../.."
for run in runs/v1 runs/v2 runs/v4; do
  if [[ -e "$run" ]]; then
    echo "Found $run. Use a fresh checkout to preserve existing models." >&2
    exit 1
  fi
done
export PYTHONPATH="$PWD/src:$PWD/experiments"
bash scripts/setup/scifact.sh
bash scripts/setup/models.sh
bash scripts/setup/deberta.sh
python experiments/experiment.py build
python experiments/experiment.py train --run runs/v1
python experiments/experiment.py evaluate --run runs/v1
python experiments/cache_features.py
python experiments/phase13.py
python experiments/cache_strong.py
python experiments/train_ensemble.py --legacy
python experiments/audit.py runs/v4
python experiments/review.py
python experiments/coverage_plot.py
RUN=runs/v4 INTEGRATION=1 python -m unittest -v
