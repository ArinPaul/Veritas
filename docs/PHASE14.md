# Phase 14 · MLflow experiment tracking and registry

[Local MLflow dashboard](http://127.0.0.1:5055/) · [Veritas API](http://127.0.0.1:8077/docs)

## 1. Explore the tracking store

To launch the dashboard, open a terminal in the Veritas root and run the following. The install is needed only when preparing a new environment.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/src:$PWD/experiments"
python -m pip install -r requirements-tracking.txt
bash mlflow-ui.sh
```

Open **Experiments → Veritas-SciFact**. Filter by `tags.kind = 'release'` and select **v2**, **v4** and **v4-replay** for comparison. Check accuracy, macro F1, contradiction precision, recall and F1. Use the run's **Artifacts → evaluation** folder for the confusion matrix, release hashes and available audit reports.

| Release | Accuracy | Macro F1 | Contradiction F1 | ECE |
|---|---:|---:|---:|---:|
| v1 | 53.33% | 0.500 | 0.458 | 0.071 |
| v2 | 65.67% | 0.617 | 0.453 | 0.062 |
| v3 | 64.00% | 0.601 | 0.430 | 0.066 |
| v4 | 67.33% | 0.661 | 0.597 | 0.069 |
| v4-replay | 67.33% | 0.661 | 0.597 | 0.069 |

The reference experiment contains 83 finished runs. A new checkout starts with an empty local database. Four historical releases were reconstructed from saved reports. Their timestamps reflect import time. One new run retrained the v4 ranking and classification heads from cached scores. The remaining 78 runs are six validation comparisons plus 72 grouped CV configurations across v3, v4 and the replay. Use `tags.kind = 'cv'` to examine candidate settings. The historical CV metrics are pooled across folds. The timing of individual folds was never recorded.

**Exercise** — Look at v4's child runs. Compare contradiction weights 1.0 and 1.4 with context and polarity enabled. Increasing that weight raised grouped recall from 64.15% to 70.44% while precision dropped from 77.27% to 70.89%. Keep CV and development metrics separate.

## 2. Run an experiment

In another terminal, start from the repository root. The tracking CLI accesses the same SQLite store with or without the dashboard running.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/src:$PWD/experiments"
python src/mlops.py compare
python src/mlops.py train trial01
```

Use a fresh name for each run. The second command is for a new experiment. The reference replay used the name v4-replay. The CLI creates a parent run, logs settings and training files, selects a configuration from 24 trials, fits the heads, calibrates on 80 claims and evaluates on 300 development claims. It records the selected parameters, raw and calibrated metrics, dataset hashes and JSON reports. A training exception marks the parent failed. Use this CLI for tracked training. The older standalone training commands still work offline without logging automatically.

This training path assumes the original Veritas datasets, MiniLM candidate cache and DeBERTa score cache are present. Follow [Phase 13](PHASE13.md) and [Phase 13B](PHASE13B.md) for a fresh checkout. Rebuild caches when changing the encoder or retrieval inputs. The replay produced byte-identical heads.json and dev.jsonl to v4. It tested reproducibility from cached features, without rerunning the transformers.

To import existing completed releases, use `python src/mlops.py sync v1 v2 v3 v4`. Repeat imports of an unchanged release are skipped using its manifest digest. This command requires the local runs directories. Historical artifacts and the MLflow store are ignored by Git.

## 3. Inspect registered models

Open **Models → VeritasClaimVerifier**. MLflow assigns its own integer version per registration.

| Registry version | Veritas release | Alias | Purpose |
|---|---|---|---|
| 1 | v2 | previous | Rollback target |
| 2 | v4 | champion | Current local selection |

Both are MLflow Python models with a claim input schema, calibrated predictions and evidence. Each includes the serving source, corpus, index, tokenizers, weights, heads and calibration manifest. v1 and v3 remain tracked experiments. Only the fusion and ensemble architectures have registry adapters.

```bash
python src/mlops.py verify champion
python src/mlops.py verify previous
```

Verification loads the registered model by immutable version and compares the predicted label, document ID and sentence ID with saved outputs on one example from each gold class. Matching the expected outputs checks packaging, even if a model got a claim wrong. Review the full evaluation metrics before promotion. Only load trusted model packages because they include executable Python.

## 4. Register, promote or roll back

For a new tracked release, run `python src/mlops.py register trial01`. Registration returns an integer version and does not move the champion alias. Use the returned version in place of N below.

```bash
python src/mlops.py verify N
python src/mlops.py promote N
python src/mlops.py compare
```

Promotion requires a ready, verified model. When replacing a champion the CLI checks the same development dataset digest and rejects decreases in accuracy, macro F1 or contradiction F1. The old champion becomes previous. These are local project defaults, not proof of generalization. Decisions made repeatedly against the same development data require independent testing before production use. Direct alias edits in the UI bypass CLI checks.

Run `python src/mlops.py rollback` to swap back to the verified previous version. This bypasses the performance comparison for recovery. Do not run parallel promotions. Alias updates are separate writes.

## 5. Serve from the registry

```bash
python src/mlops.py serve champion --port 8078
```

Visit [registry-backed FastAPI](http://127.0.0.1:8078/docs) while this command runs. It resolves the alias once, checks the release digest and starts the packaged API. Restart it to adopt an alias change. Stop with Control-C. The existing Docker deployment at 8077 is pinned independently to v4. Registry alias changes leave it untouched.

For batch scoring from the project root, load the pyfunc directly.

```python
from tracking import configure, mlflow, MODEL
import pandas as pd

configure()
model = mlflow.pyfunc.load_model(f"models:/{MODEL}@champion")
result = model.predict(pd.DataFrame({"claim": ["AIRE is expressed in some skin tumors."]}))
print(result[["version", "prediction", "confidence"]])
```

The pyfunc starts an isolated local interpreter per batch so the release can resolve its relative paths. Batch multiple claims to amortize startup. Use the long-running FastAPI process for interactive requests.

## 6. Operate and test

```bash
RUN=runs/v4 INTEGRATION=1 python -m unittest -v
```

The local integration suite passed 20 tests. CI installs the tracking dependencies and runs the unit suite. Integration tests require downloaded artifacts and are opt-in. The local dashboard binds only to 127.0.0.1. It uses SQLite in .tracking/tracking.db and local file artifacts in .tracking/artifacts. Stop writers and the dashboard before backing up the entire directory. Restore at the same absolute path because the artifact URIs include the workspace location. This setup assumes one local operator and does not provide shared authentication or remote storage.

### Implementation map

| File | Role |
|---|---|
| [tracking.py](../src/tracking.py) | SQLite setup, import, nested trials, metrics and tracked training |
| [registry.py](../src/registry.py) | Bundle creation, verification, promotion and rollback |
| [mlops.py](../src/mlops.py) | CLI and registry-backed serving |
| [model_from_code.py](../src/model_from_code.py) and [batch_inference.py](../src/batch_inference.py) | MLflow model and isolated batch prediction |
| [test_tracking.py](../tests/test_tracking.py) | Metric, import, path and promotion tests |
