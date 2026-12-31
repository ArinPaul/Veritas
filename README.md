# Veritas

Veritas checks scientific claims against **5,183 research abstracts** from [SciFact](https://aclanthology.org/2020.emnlp-main.609/). It returns a verdict, calibrated class probabilities, candidate evidence with paper and sentence IDs, and a flag for human review.

**[Frontend walkthrough](PHASE15.md) · [Results](#results) · [Run locally](#run-locally) · [Model experiments](PHASE13B.md) · [MLflow registry](PHASE14.md)**

The browser workspace lets you edit example claims, inspect highlighted evidence in each abstract, revisit checks in the current tab and explore the model’s confusion matrix. FastAPI serves the interface and model together.

## What changed when the model learned to detect contradictions?

Consider the benchmark claim *“Breast cancer development is determined exclusively by genetic factors.”* The word **exclusively** matters. Veritas v2 returned insufficient evidence. V4 predicted a contradiction and requested review.

```json
{
  "version": "v4",
  "prediction": "CONTRADICT",
  "review_required": true,
  "probabilities": {"CONTRADICT": 0.6131, "SUPPORT": 0.0315, "NEI": 0.3554},
  "candidate": {"doc_id": "18340282", "sentence_id": 2}
}
```

This is an abbreviated response for SciFact claim 185. The selected sentence describes a study design. A reviewer still needs to examine the surrounding text. The API includes that context and two alternate candidates. NEI means the available evidence is insufficient to decide.

## Architecture

```mermaid
flowchart LR
    Q[Claim] --> B[BM25]
    Q --> D[MiniLM dense search]
    B --> R[Reciprocal rank fusion]
    D --> R
    R --> C[Cross-encoder shortlist]
    C --> N[MiniLM and DeBERTa NLI]
    N --> E[Evidence reranker]
    E --> H[Weighted classifier]
    H --> T[Temperature scaling]
    T --> A[FastAPI response]
```

1. **Retrieve papers.** Combine the top 50 results from lexical and dense search. Evaluate the fused list at ten and shortlist sentences from the first four papers.
2. **Interpret evidence.** Score three sentences and a surrounding passage. A learned ranker combines relevance and natural language inference signals. The classifier also uses negation, numeric mismatches and directional language.
3. **Estimate uncertainty.** Fit temperature scaling on 80 reserved claims. Flag a prediction for review when its largest class probability is below 0.80.
4. **Track releases.** Log parameters, evaluation reports and grouped validation trials in MLflow. Verify packaged models against saved predictions before moving registry aliases.

## Results

Run `python3 results.py` to inspect aggregate scores with no additional dependencies. All rows use the same 300 labeled development claims and a custom three-way claim classification task. C-recall and C-precision refer to the contradiction class. Lower expected calibration error (ECE) is better.

| Release | Accuracy | Macro F1 | C-recall | C-precision | ECE |
|---|---:|---:|---:|---:|---:|
| [v1 · Fine-tuned MiniLM](reports/v1.json) | 53.33% | 0.500 | 42.19% | 50.00% | 0.071 |
| [v2 · Three-sentence fusion](reports/v2.json) | 65.67% | 0.617 | 37.50% | 57.14% | 0.062 |
| [v3 · Domain adaptation](reports/v3.json) | 64.00% | 0.601 | 35.94% | 53.49% | 0.066 |
| [v4 · DeBERTa ensemble](reports/v4.json) | **67.33%** | **0.661** | **57.81%** | **61.67%** | 0.069 |

**V4 caught 37 of 64 contradictions, up from 24 in v2.** It also lost five correct support predictions and three correct NEI predictions. The paired bootstrap interval for the accuracy change spans −3.0 to +6.3 percentage points. Overall accuracy on the 104 claims with unseen citations stayed at 61.54%.

Hybrid document recall@10 reached **94.10%** on 188 evidence-bearing claims. The top sentence matched an annotation on only **55.32%** of those claims. Finding the right paper leaves a substantial evidence-selection problem.

[Error analysis](reports/v4-audit.json) · [Grouped cross-validation](reports/v4-search.json) · [Local HTTP benchmark](reports/v4-loopback.json)

## Run locally

Use Python 3.12 and Bash. The unit suite runs without downloading SciFact or model weights.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tracking.txt
python -m unittest -v
```

### Build the v4 service

From a fresh checkout, run the following. The first command downloads the dataset and pinned checkpoints, builds the index, trains the required releases, regenerates local reports and runs integration tests. It requires network access, curl, tar, shasum and several GB of free space. CPU training is supported. Skip the first command if v4 is already built.

```bash
bash reproduce.sh
RUN=runs/v4 python -m uvicorn api:app --host 127.0.0.1 --port 8077 --no-access-log
```

Or, after building the models, run the service in Docker.

```bash
bash package-v4.sh
docker compose -f compose.yaml -f compose.v4.yaml up --build -d --wait
```

Open the [interactive verifier](http://127.0.0.1:8077/) to check a claim, inspect the highlighted evidence in its abstract and compare previous results. The Model insights tab shows evaluation metrics for the loaded release.

Open [Swagger UI](http://127.0.0.1:8077/docs) locally or send a claim.

```bash
curl -fsS http://127.0.0.1:8077/verify \
  -H 'Content-Type: application/json' \
  -d '{"claim":"Breast cancer development is determined exclusively by genetic factors."}'
```

### Compare experiments

After reproduction, import the local releases and start the dashboard. The optional v3 experiment is documented separately.

```bash
python mlops.py sync v1 v2 v4
python mlops.py compare
bash mlflow-ui.sh
```

Open [MLflow](http://127.0.0.1:5055/) and select **Veritas-SciFact**. The [registry guide](PHASE14.md) covers registration, prediction checks, promotion and rollback.

## Engineering notes

| Question | Read | Implementation |
|---|---|---|
| How do retrieval and calibration work? | [Baseline](BASELINE.md) | [Engine](engine.py) |
| How are hard negatives mined? | [Evidence selection](PHASE13.md) | [Fusion](fusion.py) |
| Which experiments improved contradiction recall? | [Ablations](PHASE13B.md) | [Training](train_ensemble.py) |
| How does a model reach serving? | [MLOps](PHASE14.md) | [Registry](registry.py) · [API](api.py) |

## Scope and limitations

The benchmark is a fixed collection of scientific abstracts. Development data informed experiment design, and related claims can cite the same papers. These numbers measure development performance under the custom label mapping. Official SciFact scoring also evaluates rationale sets. Confidence is an estimate of model behavior. Keep human review in the loop and avoid clinical use.

The repository contains code and aggregate metrics. Datasets, model weights, per-claim predictions, local databases and MLflow artifacts stay outside Git. See the [SciFact distribution](https://github.com/allenai/scifact), [MiniLM encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [reranker](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2), [MiniLM NLI](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768) and [DeBERTa NLI](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli) for upstream documentation and terms.
