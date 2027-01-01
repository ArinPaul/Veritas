# Veritas

**[Check a scientific claim on Azure](https://veritas.blackground-4756f7f1.westus3.azurecontainerapps.io/)** · [Interactive API docs](https://veritas.blackground-4756f7f1.westus3.azurecontainerapps.io/docs) · [Nine saved examples](https://arinpaul.github.io/Veritas/)

Veritas searches **5,183 scientific abstracts**, ranks candidate evidence and estimates whether the retrieved research supports or contradicts a claim. It shows the source sentences, probabilities for all three labels and a flag for human review.

The Azure app runs **v4** and accepts custom claims. The first request after a period of inactivity can take longer while the container starts. The GitHub Pages demo works independently with saved v4 predictions. Use **Live verifier** there to switch to Azure.

| What to explore | Where to start |
|---|---|
| Trace a prediction back to a paper | [Worked example](#a-contradiction-you-can-inspect) · [HTTP API](#http-api) |
| Understand the model | [Architecture](#architecture) · [Dataset and splits](#dataset-and-splits) |
| Compare experiments | [Results](#results) · [Evidence and review](#evidence-and-review) · [Full evaluation guide](docs/evaluation.md) |
| Reproduce and serve the models | [Run locally](#run-locally) · [MLflow](#experiment-tracking-and-model-registry) · [Azure deployment](#azure-deployment) |

**Key finding.** On the reused SciFact development split, v6 got 207/300 claims right and deployed v4 got 202/300. The five-claim lead is inconclusive. Both scored **48/86 (55.81%)** on a separate [HealthVer transfer check](docs/evaluation.md#external-transfer-check) with supplied evidence pools. V6B ranked an annotated sentence first most often on SciFact dev (59.57%).

## A contradiction you can inspect

**Claim** · “Ultrasound guidance significantly raises the number of traumatic procedures when attempting needle insertion.”

**Retrieved evidence** · “Ultrasound imaging also significantly reduced the risk of traumatic procedures (risk ratio 0.27 (0.11 to 0.67), P=0.005)…”

V4 predicts **CONTRADICT at 87.73%**. The claim says *raises* and the annotated sentence says *reduced*. The [study](https://pubmed.ncbi.nlm.nih.gov/23532866/) covers lumbar punctures and epidural catheterisations. That scope matters when interpreting the broader claim. On Azure, choose **Radiology → Verify claim → Read abstract**. The saved demo uses **View result**. SciFact claim 1339 maps to paper 15482274, sentence 10 (API index 9).

## HTTP API

Send a single English statement containing 3–500 characters. The public service accepts requests without a key. Use public, non-sensitive examples.

```bash
BASE_URL="https://veritas.blackground-4756f7f1.westus3.azurecontainerapps.io"
curl -fsS "$BASE_URL/verify" \
  -H 'Content-Type: application/json' \
  -d '{"claim":"Ultrasound guidance significantly raises the number of traumatic procedures when attempting needle insertion."}'
```

The example returns these fields, shown with rounded probabilities and abbreviated evidence metadata.

```json
{
  "version": "v4",
  "prediction": "CONTRADICT",
  "probabilities": {"CONTRADICT": 0.8773, "SUPPORT": 0.0400, "NEI": 0.0827},
  "review_required": false,
  "candidate": {"doc_id": "15482274", "sentence_id": 9}
}
```

| Endpoint | Purpose |
|---|---|
| `POST /verify` | Return a prediction, probabilities, review decision, top sentence, alternatives and model context. V6 and v6B also return passages with sentence IDs. |
| [GET /papers/15482274](https://veritas.blackground-4756f7f1.westus3.azurecontainerapps.io/papers/15482274) | Read the title and abstract. Index the abstract with the zero-based `sentence_id` to check the source. |
| [GET /model](https://veritas.blackground-4756f7f1.westus3.azurecontainerapps.io/model) | Inspect the active version, corpus size, label order, temperature, threshold and development metrics. |
| [GET /ready](https://veritas.blackground-4756f7f1.westus3.azurecontainerapps.io/ready) | Check readiness and the loaded release. |

The [API](src/api.py) returns HTTP 422 for invalid input and 404 for an unknown paper. A process handles one inference at a time. If it is busy, `/verify` returns 503 with `Retry-After: 1`.

## Architecture

The deployed pipeline separates finding a relevant sentence from deciding what it says about a claim.

```mermaid
flowchart TD
    UI[Browser or API client] --> API[FastAPI]
    API --> B[BM25 lexical search]
    API --> D[MiniLM dense search]
    B --> R[Reciprocal rank fusion]
    D --> R
    R --> S[Four papers and up to twelve sentences]
    S --> C[MiniLM cross-encoder and shortlist]
    C --> N[MiniLM and DeBERTa sentence NLI]
    C --> P[DeBERTa context NLI]
    N --> E[Learned sentence reranker]
    E --> H[Weighted claim classifier]
    P --> H
    H --> T[Temperature scaling and review decision]
    E --> O[Verdict and source evidence]
    T --> O
```

1. **Index the corpus.** [The index builder](src/engine.py) concatenates paper titles and abstract sentences. It mean-pools MiniLM token embeddings with an attention mask, normalizes them and stores 384-dimensional vectors in NumPy. The index filename includes the corpus hash and encoder revision.
2. **Retrieve papers.** [Hybrid retrieval](src/evidence.py) pairs BM25 term matching with cosine similarity over normalized vectors. Each list contributes up to 50 papers. Reciprocal rank fusion sums `1 / (60 + rank)` across lists. The service retains ten papers and searches the first four for sentences.
3. **Select evidence.** Lexical overlap yields up to four sentences from each of the first two papers and two from each of the next two. A cross-encoder scores claim–sentence pairs. V4 combines those scores with document rank, position and overlap to shortlist three sentences.
4. **Run natural language inference (NLI).** The evidence is the premise and the claim is the hypothesis. [MiniLM and DeBERTa](src/ensemble.py) score each sentence. DeBERTa also reads the first shortlisted sentence with its neighbors and paper title. This context can differ from the final top-ranked sentence.
5. **Predict and calibrate.** A supervised ranker estimates sentence relevance. A regularized classifier combines rank scores, pooled NLI logits, context, negation, numerical differences and direction-of-effect cues. [Grouped model selection](experiments/train_ensemble.py) chose a 1.4× weight for contradictions in v4. A fitted temperature rescales logits before softmax. A maximum probability below 0.80 triggers review.

## Dataset and splits

[SciFact](https://github.com/allenai/scifact) supplies claims, paper identifiers and sentence-level rationales. [The original paper](https://aclanthology.org/2020.emnlp-main.609/) describes the task. [Setup](scripts/setup/scifact.sh) verifies the archive SHA-256 and extracts the corpus and labeled train and development splits. Retrieval receives the claim text and searches the corpus without access to the annotated citations.

| Labeled split | SUPPORT | CONTRADICT | NEI | Total |
|---|---:|---:|---:|---:|
| Train | 332 | 173 | 304 | 809 |
| Development | 124 | 64 | 112 | 300 |

**SUPPORT** means the evidence supports the claim. **CONTRADICT** means it conflicts with the claim. **NEI** means there is insufficient evidence. For this three-way benchmark, [the label mapping](src/engine.py) uses the first available evidence label and assigns NEI when there is no evidence annotation.

- **Training and selection.** V4 and later experiments use 723 training claims in four folds. [Connected groups of claims](experiments/phase13b.py) sharing citations stay in the same fold. The final model is refit on the pooled training data.
- **Calibration.** A separate 80 training claims determine the temperature by minimizing negative log likelihood. The split logic excludes six additional claims to avoid citation overlap across partitions.
- **Evaluation.** All releases use the same 300 development claims. Only 188 have annotated evidence for sentence metrics. The [citation audit](reports/v4-audit.json) also reports performance on 104 development claims with unseen citations.

Development results informed multiple iterations. The scores below measure custom claim classification and evidence retrieval. Official SciFact scoring also evaluates complete rationale sets. Generalization to new papers needs a fresh evaluation.

## Results

Run `python3 experiments/results.py` to inspect aggregate scores with no additional dependencies. All rows use the same 300 labeled development claims and a custom three-way claim classification task. C-recall and C-precision refer to the contradiction class. Macro F1 averages the three class F1 scores equally. Expected calibration error (ECE) measures the gap between confidence and observed accuracy across ten bins. Lower is better.

| Release | Accuracy | Macro F1 | C-recall | C-precision | ECE |
|---|---:|---:|---:|---:|---:|
| [v1 · Fine-tuned MiniLM](reports/v1.json) | 53.33% | 0.500 | 42.19% | 50.00% | 0.071 |
| [v2 · Three-sentence fusion](reports/v2.json) | 65.67% | 0.617 | 37.50% | 57.14% | 0.062 |
| [v3 · Domain adaptation](reports/v3.json) | 64.00% | 0.601 | 35.94% | 53.49% | 0.066 |
| [v4 · DeBERTa ensemble (default)](reports/v4.json) | 67.33% | 0.661 | 57.81% | 61.67% | 0.069 |
| [v5 · Six-sentence candidate](reports/v5.json) | 67.67% | 0.662 | 54.69% | 62.50% | 0.057 |
| [v5B · Hard negatives](reports/v5b.json) | 68.00% | 0.665 | 56.25% | 61.02% | 0.041 |
| [v6 · Multi-sentence reasoning](reports/v6.json) | 69.00% | 0.676 | 59.38% | 60.32% | 0.056 |
| [v6B · SciFact NLI](reports/v6b.json) | 68.33% | 0.666 | 54.69% | 61.40% | 0.048 |

### How much confidence should we put in the difference?

V6 corrected 15 v4 mistakes and introduced 10. The [paired comparison](reports/paired-dev.json) gives a **+1.67 percentage point** difference with a 95% citation-group bootstrap interval of **−1.64 to +4.97 points**. All eight releases used the same dev split. Model selection and repeated comparisons limit what that interval can tell us.

We also froze both releases and evaluated them once on a filtered subset of [HealthVer](https://github.com/sarrouti/HealthVer). V6 gained two correct predictions and lost two. These claims come with candidate passages, so a separate full-corpus test on new papers is still needed. [Protocol and exclusions](docs/evaluation.md#external-transfer-check) · [Aggregate results](reports/healthver.json)

### What changed across releases?

| Experiment | Change and measured outcome |
|---|---|
| [V5](docs/evaluation.md#v5-experiment-design) | A wider six-sentence shortlist found annotated evidence on 156 of 188 claims, versus 145 for a six-sentence control. Top-three hits increased from 134 in v4 to 140. |
| [V5B](docs/evaluation.md#v5b-hard-negative-experiment) | Fine-tuned the final MiniLM feed-forward sublayer and scoring head on 1,225 pairs. Hard negatives and random negatives tied on first-sentence hits. Hard negatives yielded two more correct verdicts in the [matched comparison](reports/v5b-ablation.json). |
| [V6](docs/evaluation.md#v6-multi-sentence-reasoning) | Added joint NLI on reranked sentences and a separate paper overview. Accuracy rose from 204/300 to 207/300. Both v5B and v6 got 4 of the 10 claims requiring multiple sentences right. |
| [V6B](docs/evaluation.md#v6b-domain-specific-nli) | Fine-tuned DeBERTa's last feed-forward sublayer, pooler and classifier on 1,307 scientific examples. Against v6, it gained four first-sentence hits but lost two correct verdicts. The [frozen control](reports/v6b-ablation.json) got one more verdict right than the adapted model. |

### Why v4 is deployed

V4 is the verified MLflow champion. V6 caught one additional contradiction but made 12 errors among 93 unflagged claims, compared with seven among 91 for v4. V6B made six errors among 88 unflagged claims and caught two fewer contradictions overall than v4. The [v6B review analysis](reports/v6b-review.json) compares the models at equal coverage. The public service stays on the established v4 release while these trade-offs are evaluated.

## Evidence and review

| Release | First sentence matches | Correct label and first sentence | Unflagged at 0.80 | Correct among unflagged |
|---|---:|---:|---:|---:|
| V4 | 104/188 | 87/188 | 91/300 (30.33%) | 84/91 (92.31%) |
| V6 | 108/188 | 90/188 | 93/300 (31.00%) | 81/93 (87.10%) |
| V6B | 112/188 | 93/188 | 88/300 (29.33%) | 82/88 (93.18%) |

A sentence hit requires the annotated paper ID and sentence index. A single hit may cover only part of a rationale. For a failure case, open **Cell biology** in the [saved demo](https://arinpaul.github.io/Veritas/). V4 clears the review threshold, yet its top sentence discusses mitoptosis and does not establish the claim about apoptosis.

**Matched baseline.** Frozen DeBERTa on the v4 top sentence scored 57.67% accuracy and 0.570 macro F1. Full v4 gained 9.67 percentage points in accuracy. Contradiction precision increased from 48.68% to 61.67% at equal recall. V4 also uses context and other candidates. [See all three baselines](docs/evaluation.md#2-what-does-the-classifier-add).

**Validation gap.** The selected v4 configuration scored 75.10% across four citation-grouped folds and 67.33% on dev. A separate [out-of-fold stack](reports/v4-oof.json) scored 75.52% in grouped validation and 67.00% on dev. Cross-fitting the sentence ranker did not close the gap. The biggest subgroup drop occurs when the annotated sentence makes the shortlist but loses reranking. [Gap analysis](docs/evaluation.md#4-why-validation-looks-better).

**V4 caught 37 of 64 contradictions, up from 24 in v2.** It also lost five correct support predictions and three correct NEI predictions. The paired bootstrap interval for the accuracy change spans −3.0 to +6.3 percentage points. Overall accuracy on the 104 claims with unseen citations stayed at 61.54%.

Hybrid document recall@10 reached **94.10%** on 188 evidence-bearing claims. The top sentence matched an annotation on only **55.32%** of those claims. The annotated sentence was missing from all three candidates on 54 claims. A wider experimental shortlist recovered 21 of those. Adding features to the existing reranker gained only one net top hit. [Evidence experiments](docs/evaluation.md#3-where-evidence-disappears).

### How often does v4 ask for review?

![Coverage versus accuracy at different thresholds on 300 SciFact dev claims](web/coverage.svg)

We retained **0.80** after inspecting dev trade-offs. On SciFact dev, v4 achieved **92.31% selective accuracy (84/91) at 30.33% coverage (91/300)**. On the HealthVer subset this fell to **60.71% (17/28) at 32.56% coverage (28/86)**. On SciFact dev it flagged 209 claims for review. Lowering the cutoff to 0.70 would save 58 reviews but leave 17 more errors unflagged. [Review trade-offs and reproduction](docs/evaluation.md) · [Full threshold sweep](reports/v4-review.json)

[Error analysis](reports/v4-audit.json) · [Grouped cross-validation](reports/v4-search.json) · [Local HTTP benchmark](reports/v4-loopback.json)

## Run locally

Use Python 3.12 and Bash. The unit suite runs without downloading SciFact or model weights.

```bash
git clone https://github.com/ArinPaul/Veritas.git
cd Veritas
python3.12 -m venv .venv
source .venv/bin/activate
export PYTHONPATH="$PWD/src:$PWD/experiments"
python -m pip install -r requirements-tracking.txt
python -m unittest -v
```

### Build the v4 service

From a fresh checkout, run the following. The first command downloads the dataset and pinned checkpoints, builds the index, trains the required releases, regenerates local reports and runs integration tests. It requires network access, curl, tar, shasum and several GB of free space. CPU training is supported. Skip the first command if v4 is already built.

```bash
bash scripts/reproduce/v4.sh
RUN=runs/v4 python -m uvicorn --app-dir src api:app --host 127.0.0.1 --port 8077 --no-access-log
```

Or, after building the models, run the service in Docker.

```bash
bash scripts/package.sh v4
docker compose -f deploy/compose/compose.yaml -f deploy/compose/compose.v4.yaml up --build -d --wait
```

Open the [interactive verifier](http://127.0.0.1:8077/) to check a claim, inspect the highlighted evidence in its abstract and compare previous results. The Model insights tab shows evaluation metrics for the loaded release.

### Reproduce v6 and v6B

Run these stages in order after building v4. Each stage reuses earlier caches and stops if its output directory already exists. Skip completed stages. V3 is an independent historical experiment.

```bash
bash scripts/reproduce/v5.sh
bash scripts/reproduce/v5b.sh
bash scripts/reproduce/v6.sh
bash scripts/reproduce/v6b.sh
python experiments/results.py
```

To compare both releases locally, use the same [packaging script](scripts/package.sh) with different release names. Docker Compose 2.24.4 or later supports the port overrides in these files.

```bash
bash scripts/package.sh v6
bash scripts/package.sh v6b
docker compose -p veritas-v6 -f deploy/compose/compose.yaml -f deploy/compose/compose.v6.yaml up --build -d --wait
docker compose -p veritas-v6b -f deploy/compose/compose.yaml -f deploy/compose/compose.v6b.yaml up --build -d --wait
python experiments/check_v5.py --v6b
```

The [benchmark](experiments/check_v5.py) warms up [v6](http://127.0.0.1:8082/) and [v6B](http://127.0.0.1:8083/), rotates request order and checks 30 claims per service against saved verdicts, top evidence and passage IDs. The [recorded local run](reports/v6b-loopback.json) measured median latency of 1.48 seconds for v6 and 1.91 seconds for v6B. These timings describe sequential local requests and exclude Azure cold starts.

## Experiment tracking and model registry

[MLflow tracking](src/tracking.py) stores release parameters, metrics, dataset hashes, evaluation reports and available validation artifacts locally. The [registry](src/registry.py) packages the corpus, index, code and weights after checking the release manifest. Registering a model creates a numbered version. Verification reloads that package and compares predictions and source IDs with saved examples.

```bash
python src/mlops.py sync v1 v2 v4
# After reproducing the later candidates
python src/mlops.py sync v5 v5b v6 v6b
python src/mlops.py register v4
python src/mlops.py compare
bash scripts/mlflow-ui.sh
```

Open [MLflow](http://127.0.0.1:5055/) and select **Veritas-SciFact**. Run `python src/mlops.py verify NUMBER` with the version returned by registration. The promotion gate checks verification, development-set identity, accuracy, macro F1 and contradiction F1 against the current champion. The registry preserves a `previous` alias for rollback. Changing an alias does not redeploy Azure.

## Azure deployment

[Veritas on Azure](https://veritas.blackground-4756f7f1.westus3.azurecontainerapps.io/) serves the browser interface and FastAPI from one Linux container in West US 3. The image includes v4 weights, a frozen SciFact corpus and a prebuilt vector index. Startup verifies the manifest before serving traffic. The app reads its models offline.

| Component | Configuration |
|---|---|
| Public ingress | HTTPS to container port 8000 |
| Compute | Azure Container Apps Consumption, 1.25 vCPUs and 2.5 GiB per replica |
| Scaling | Zero to one replica. The next request after scale-down starts the service again. |
| Image storage | Private Azure Container Registry, Basic tier. A managed identity has registry-scoped `AcrPull` access. |
| Release path | [Base image](Dockerfile) → [bundled Azure image](deploy/azure.Dockerfile) → [deployment script](deploy/azure-student.sh) → [smoke test](deploy/check_azure.py) |

**Verify the running deployment** without an Azure account or local model files.

```bash
python3 deploy/check_azure.py https://veritas.blackground-4756f7f1.westus3.azurecontainerapps.io
```

**Deploy a separate instance** after building v4 locally. The helper targets an enabled Azure for Students subscription with its spending limit on. It needs Docker Buildx, the Azure CLI, a permitted region, registered Container Apps, Container Registry and Managed Identity providers, and permission to create resources and assign the registry role. The script creates or updates a public app in `veritas-student-rg`. It consumes Azure credits, and the private registry incurs charges even while compute is scaled to zero. Budget alerts are configured separately.

```bash
bash scripts/package.sh v4
docker buildx build --platform linux/amd64 --load -t veritas:azure-base .
docker buildx build --platform linux/amd64 --load -f deploy/azure.Dockerfile -t veritas:azure-v4 bundle-v4
az login
# Set AZURE_SUBSCRIPTION_ID and AZURE_REGION for your own subscription.
bash deploy/azure-student.sh "$AZURE_SUBSCRIPTION_ID" "$AZURE_REGION"
```

Run the smoke test with the URL printed by the script. It checks the frontend, readiness, model metadata, the radiology prediction and the exact evidence sentence in the source abstract.

### Continuous integration and GitHub Pages

[CI](.github/workflows/test.yml) checks Bash syntax, reads the release reports, installs the CPU dependencies and runs the offline tests. The [Pages workflow](.github/workflows/pages.yml) tests and publishes the [static preview](https://arinpaul.github.io/Veritas/) from an explicit asset list and [nine saved results](deploy/examples.json). Azure deployment runs separately. Preview the static site with `python deploy/build.py /tmp/veritas-preview` followed by `python -m http.server 8090 --bind 127.0.0.1 --directory /tmp/veritas-preview`.

## Repository map

| Directory | Key entry points |
|---|---|
| [src/](src/) | [API](src/api.py), [v4 ensemble](src/ensemble.py), [passage inference](src/v6.py), [scientific NLI](src/v6b.py) |
| [experiments/](experiments/) | [V4 selection](experiments/train_ensemble.py), [v6 training](experiments/train_v6.py), [domain adaptation](experiments/adapt_v6b.py), [v6B evaluation](experiments/train_v6b.py) |
| [reports/](reports/) | Aggregate scores, validation trials, error audits, ablations and release manifests |
| [docs/](docs/) | [Evaluation methods, failure analysis and reproduction](docs/evaluation.md) |
| [tests/](tests/) | Offline tests and opt-in model parity checks |
| [web/](web/) | Browser verifier, highlighted abstracts, session history and model insights |
| [scripts/](scripts/) | [Dataset and model downloads](scripts/setup/), [release reproduction](scripts/reproduce/), [packaging](scripts/package.sh) and [MLflow](scripts/mlflow-ui.sh) |
| [deploy/](deploy/) | [Docker Compose configurations](deploy/compose/), Azure packaging, deployment, live checks and static site generation |

## Scope and limitations

Veritas searches a fixed snapshot of abstracts. It can miss newer findings, overlook qualifications in a full paper or return a related sentence that does not establish the verdict. A high probability measures model confidence. Review the underlying study before relying on a claim. This research demo is unsuitable for clinical decisions.

The static preview uses nine saved examples and their source abstracts. Full datasets, model weights, complete prediction logs, local databases and MLflow artifacts stay outside Git. See the [SciFact distribution](https://github.com/allenai/scifact), [MiniLM encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [reranker](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2), [MiniLM NLI](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768) and [DeBERTa NLI](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli) for upstream documentation and terms.
