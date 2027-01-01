#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .tracking/artifacts
export MLFLOW_ENABLE_TELEMETRY=false MLFLOW_DISABLE_AGENT_HINT=1
exec .venv/bin/mlflow server --host 127.0.0.1 --port 5055 --workers 1 \
  --backend-store-uri "sqlite:///$PWD/.tracking/tracking.db" \
  --default-artifact-root "file://$PWD/.tracking/artifacts" --no-serve-artifacts
