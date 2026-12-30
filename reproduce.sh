#!/usr/bin/env bash
# Run in a fresh checkout with the project virtual environment active.
set -euo pipefail
cd "$(dirname "$0")"
for run in runs/v1 runs/v2 runs/v4; do
  if [[ -e "$run" ]]; then
    echo "Found $run. Use a fresh checkout to preserve existing models." >&2
    exit 1
  fi
done
bash setup.sh
bash models.sh
bash deberta.sh
python experiment.py build
python experiment.py train --run runs/v1
python experiment.py evaluate --run runs/v1
python cache_features.py
python phase13.py
python cache_strong.py
python train_ensemble.py
python audit.py runs/v4
RUN=runs/v4 INTEGRATION=1 python -m unittest -v
