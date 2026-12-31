# Veritas

Veritas checks scientific claims against **5,183 research abstracts** from [SciFact](https://aclanthology.org/2020.emnlp-main.609/). It returns a verdict, calibrated class probabilities, candidate evidence with paper and sentence IDs, and a flag for human review.

**[Try the live demo](https://arinpaul.github.io/Veritas/) · [Results](#results) · [Evaluation](docs/evaluation.md) · [Run locally](#run-locally)**

The public demo lets you explore nine precomputed v4 predictions, inspect highlighted source passages and compare model confidence with evidence quality. Select **View result** for the radiology example. Choose **Shuffle** once and select **Cell biology** to see how a high-confidence prediction can cite the wrong evidence. Run the FastAPI service locally to check your own claims.

## A contradiction you can inspect

**Claim** · “Ultrasound guidance significantly raises the number of traumatic procedures when attempting needle insertion.”

**Retrieved evidence** · “Ultrasound imaging also significantly reduced the risk of traumatic procedures (risk ratio 0.27 (0.11 to 0.67), P=0.005)…”

V4 predicts **CONTRADICT at 87.73%**. The claim says *raises* and the annotated sentence says *reduced*. The [study](https://pubmed.ncbi.nlm.nih.gov/23532866/) covers lumbar punctures and epidural catheterisations. That scope matters when interpreting the broader claim. In the verifier, choose **Radiology → View result → Read abstract**. SciFact claim 1339 maps to paper 15482274, sentence 10 (API index 9).

## Repository map

| Directory | Start here |
|---|---|
| [src/](src/) | [FastAPI](src/api.py), [retrieval](src/evidence.py), [ensemble inference](src/ensemble.py) and [registry](src/registry.py) |
| [experiments/](experiments/) | [Training and selection](experiments/train_ensemble.py), [baseline and error analysis](experiments/review.py) |
| [tests/](tests/) | Offline unit tests and opt-in model parity checks |
| [docs/](docs/) | [Evaluation guide](docs/evaluation.md), with baselines, evidence analysis and threshold selection |
| [reports/](reports/) | Aggregate results, grouped validation and release manifests |
| [web/](web/) | Interactive verifier, evidence reader and model insights |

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

Run `python3 experiments/results.py` to inspect aggregate scores with no additional dependencies. All rows use the same 300 labeled development claims and a custom three-way claim classification task. C-recall and C-precision refer to the contradiction class. Lower expected calibration error (ECE) is better.

| Release | Accuracy | Macro F1 | C-recall | C-precision | ECE |
|---|---:|---:|---:|---:|---:|
| [v1 · Fine-tuned MiniLM](reports/v1.json) | 53.33% | 0.500 | 42.19% | 50.00% | 0.071 |
| [v2 · Three-sentence fusion](reports/v2.json) | 65.67% | 0.617 | 37.50% | 57.14% | 0.062 |
| [v3 · Domain adaptation](reports/v3.json) | 64.00% | 0.601 | 35.94% | 53.49% | 0.066 |
| [v4 · DeBERTa ensemble (default)](reports/v4.json) | 67.33% | 0.661 | 57.81% | 61.67% | 0.069 |
| [v5 · Six-sentence candidate](reports/v5.json) | 67.67% | 0.662 | 54.69% | 62.50% | 0.057 |
| [v5B · Hard negatives](reports/v5b.json) | 68.00% | 0.665 | 56.25% | 61.02% | 0.041 |

**V5B hard negatives.** Fine-tuning the last MiniLM feed-forward sublayer and reranking six sentences yielded 108/188 top evidence hits and 204/300 correct verdicts. Random negatives tied hard negatives on top evidence hits. V4 remains the default because it catches more contradictions and sends fewer claims to review. [See the controlled comparison and reproduction steps](docs/evaluation.md#v5b-hard-negative-experiment).

**V5 experiment.** The new reranker increased sentence hit@3 from 71.28% to 74.47% and hit@1 from 55.32% to 56.38%. It delivered one additional correct verdict in 300 claims and caught two fewer contradictions. Both the accuracy and hit@1 confidence intervals include zero change. V4 remains the default. [Reproduce v5 and inspect the comparison](docs/evaluation.md#v5-experiment-design).

**Matched baseline.** Frozen DeBERTa on the same top sentence scored 57.67% accuracy and 0.570 macro F1. Full v4 gained 9.67 percentage points in accuracy. Contradiction precision increased from 48.68% to 61.67% at equal recall. V4 also uses context and other candidates. [See all three baselines](docs/evaluation.md#2-what-does-the-classifier-add).

**Validation gap.** The selected configuration scored 75.10% across four citation-grouped folds and 67.33% on dev. Matching dev label frequencies leaves validation at 75.15%. The biggest subgroup drop occurs when the annotated sentence makes the shortlist but loses reranking. [Gap analysis](docs/evaluation.md#4-why-validation-looks-better).

**V4 caught 37 of 64 contradictions, up from 24 in v2.** It also lost five correct support predictions and three correct NEI predictions. The paired bootstrap interval for the accuracy change spans −3.0 to +6.3 percentage points. Overall accuracy on the 104 claims with unseen citations stayed at 61.54%.

Hybrid document recall@10 reached **94.10%** on 188 evidence-bearing claims. The top sentence matched an annotation on only **55.32%** of those claims. The annotated sentence was missing from all three candidates on 54 claims. A wider experimental shortlist recovered 21 of those. Adding features to the existing reranker gained only one net top hit. [Evidence experiments](docs/evaluation.md#3-where-evidence-disappears).

### How often does v4 ask for review?

![Coverage versus accuracy at different thresholds on 300 SciFact dev claims](web/coverage.svg)

At the **0.80** cutoff, 84 of 91 unflagged predictions were correct (92.31%). The other 209 claims went to review. Lowering the cutoff to 0.70 would save 58 reviews but leave 17 more errors unflagged. We retain 0.80 for the demo because it prioritizes accuracy among unflagged claims. [Review trade-offs and reproduction](docs/evaluation.md) · [Full threshold sweep](reports/v4-review.json)

[Error analysis](reports/v4-audit.json) · [Grouped cross-validation](reports/v4-search.json) · [Local HTTP benchmark](reports/v4-loopback.json)

## Run locally

Use Python 3.12 and Bash. The unit suite runs without downloading SciFact or model weights.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
export PYTHONPATH="$PWD/src:$PWD/experiments"
python -m pip install -r requirements-tracking.txt
python -m unittest -v
```

### Build the v4 service

From a fresh checkout, run the following. The first command downloads the dataset and pinned checkpoints, builds the index, trains the required releases, regenerates local reports and runs integration tests. It requires network access, curl, tar, shasum and several GB of free space. CPU training is supported. Skip the first command if v4 is already built.

```bash
bash reproduce.sh
RUN=runs/v4 python -m uvicorn --app-dir src api:app --host 127.0.0.1 --port 8077 --no-access-log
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
  -d '{"claim":"Ultrasound guidance significantly raises the number of traumatic procedures when attempting needle insertion."}'
```

### Compare experiments

After reproduction, import the local releases and start the dashboard. V3 is an optional historical experiment.

```bash
python src/mlops.py sync v1 v2 v4
python src/mlops.py compare
bash mlflow-ui.sh
```

Open [MLflow](http://127.0.0.1:5055/) and select **Veritas-SciFact**. Use the [registry CLI](src/mlops.py) to register and verify a model before changing its serving alias.

### Static demo

[GitHub Actions](.github/workflows/pages.yml) publishes only the generated static files from main. The [builder](deploy/build.py) uses [saved examples](deploy/examples.json) so the public page runs without a model server. To preview locally, run `python deploy/build.py /tmp/veritas-preview` and `python -m http.server 8090 --bind 127.0.0.1 --directory /tmp/veritas-preview`.

## Scope and limitations

The benchmark is a fixed collection of scientific abstracts. Development data informed experiment design, and related claims can cite the same papers. These numbers measure development performance under the custom label mapping. Official SciFact scoring also evaluates rationale sets. Confidence is an estimate of model behavior. Keep human review in the loop and avoid clinical use.

The static preview uses nine saved examples and their source abstracts. Full datasets, model weights, complete prediction logs, local databases and MLflow artifacts stay outside Git. See the [SciFact distribution](https://github.com/allenai/scifact), [MiniLM encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [reranker](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2), [MiniLM NLI](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768) and [DeBERTa NLI](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli) for upstream documentation and terms.
