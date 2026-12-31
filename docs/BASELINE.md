# Veritas v1 · Retrieval and inference baseline

An evidence-first NLP project for scientific claims. Veritas searches 5,183 abstracts, returns a candidate sentence with its paper and sentence IDs, and estimates support, contradiction or insufficient evidence (NEI). It runs locally after setup.

**Status** · Evaluated research baseline with a containerized API. Claims are assessed against a fixed collection. A candidate can be irrelevant, a correct prediction can lack supporting evidence, and a model probability cannot establish scientific truth. Keep human review in the loop. Do not use this for clinical decisions.

## Try it

Open [interactive API docs](http://127.0.0.1:8077/docs) with the container running. Expand POST /verify and choose **Try it out**, or run

```bash
curl -fsS http://127.0.0.1:8077/verify \
  -H 'Content-Type: application/json' \
  -d '{"claim":"AIRE is expressed in some skin tumors."}'
```

The local v1 run returned SUPPORT at 85.8%, paper 12580014, sentence 1 (zero-based). Read the sentence and check whether its population and conditions justify the claim. Then try “0-dimensional biomaterials show inductive properties.” Veritas returned SUPPORT at 42.4% with review enabled. SciFact labels this NEI. The selected paper concerns developmental patterning. The word “inductive” alone was a poor guide.

## Measured results

[Full run](../reports/v1.json) · [Paired baseline](../reports/v1-comparison.json) · [Error analysis](../reports/v1-audit.json) · [Local packages](../reports/environment.txt)

| SciFact development metric | Baseline | Veritas v1 |
|---|---:|---:|
| Mean document recall@10, 188 evidence-bearing claims | BM25 92.42% / dense 91.17% | Hybrid 94.10% |
| Any annotated sentence at rank 1, same claims | — | 51.60% |
| Three-way claim accuracy, 300 claims | Frozen NLI 49.00% | Tuned NLI 53.33% |
| Macro F1 | Frozen NLI 0.471 | Tuned NLI 0.500 |
| Expected calibration error, 10 bins | Tuned before scaling 0.171 | After scaling 0.071 |
| Negative log likelihood | 1.027 | 0.933 |

Training improved the point estimate by 4.33 percentage points. The paired claim bootstrap 95% interval spans −2.67 to +11.33 points. Related claims can share papers, so the independence assumption is imperfect. The improvement remains uncertain. Single-query CPU p95 was 153 ms during local evaluation, excluding HTTP and startup. This does not measure concurrent throughput.

## Step 1 · Frame the research question

Can better paper retrieval lead to more correct, grounded verdicts? Start with [Wadden et al.](https://aclanthology.org/2020.emnlp-main.609/) and the [SciFact distribution](https://github.com/allenai/scifact). The corpus fits in memory, and sentence annotations let us trace errors. [FEVER](https://aclanthology.org/N18-1074/) is a useful later extension for broader Wikipedia claims. Keep its metrics separate because the domain and evidence distribution change.

Our task collapses evidence annotations into one claim label. The labeled splits have no conflicting nonempty labels. Empty evidence maps to NEI. This is a custom diagnostic evaluation. Official SciFact scoring requires document and rationale handling beyond this single-sentence system.

## Step 2 · Reproduce the inputs

Run commands from the repository root in Bash with Python 3.12. For a fresh checkout use

```bash
python3.12 -m venv .venv
source .venv/bin/activate
export PYTHONPATH="$PWD/src:$PWD/experiments"
python -m pip install -r requirements.txt
bash setup.sh
bash models.sh
python experiments/experiment.py build
```

The data script checks the archive SHA-256 before extraction. The model script uses fixed Hugging Face revisions. Keep datasets, weights and individual predictions outside Git. Review upstream licenses before redistribution. On an existing checkout activate the environment and use a new run name when training. Reserve runs/v2 for Phase 13.

## Step 3 · Trace retrieval and inference

```mermaid
flowchart LR
    A[Claim] --> B[BM25 top 50]
    A --> C[MiniLM top 50]
    B --> D[Rank fusion]
    C --> D
    D --> E[10 abstracts]
    E --> F[Up to 20 sentences]
    F --> G[Cross-encoder]
    G --> H[Best sentence + claim]
    H --> I[Tuned NLI]
    I --> J[Temperature scaling]
    J --> K[Prediction + review flag]
```

Read [engine.py](../src/engine.py) in execution order.

1. BM25 scores title and abstract tokens. It helps with rare names. [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) embeds the first 256 tokens with normalized masked pooling. Exact cosine search is inexpensive for a 5,183 × 384 matrix.
2. [Reciprocal rank fusion](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf) sums 1/(60 + rank) across both lists, avoiding a common score scale. Compare recall before changing candidate counts.
3. Per paper, shortlist two sentences by length-adjusted IDF overlap. The [MS MARCO cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) jointly scores each claim and sentence for relevance. A contradiction can be highly relevant.
4. [MiniLM NLI](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768) takes the winning sentence as premise and claim as hypothesis. A single sentence can omit necessary context. Neither retrieval score directly estimates truth.

## Step 4 · Fine-tune and calibrate

```bash
python experiments/experiment.py train --run runs/v1
python experiments/experiment.py evaluate --run runs/v1
python experiments/compare.py runs/v1
python experiments/audit.py runs/v1
```

Training refuses to overwrite a run. Evaluation replaces that run's predictions and report.

Of 809 training claims, 173 enter calibration by smallest cited ID modulo five. Six more share papers with calibration and are excluded. The other 630 generate 962 pairs. Each annotated rationale supplies a positive or contradictory premise, concatenating its sentences. For NEI, the best lexical match from the first cited paper supplies a weak neutral example. This training distribution differs from retrieved sentences at inference.

Seed 42, batch size 8, AdamW at 2e-5, gradient clipping at 1, two epochs. Update the final transformer block and classification head. Mean batch cross-entropy fell from 1.027 to 0.840. CPU is supported. Set DEVICE=cuda on a compatible installation. Exact results can vary across hardware.

[Temperature scaling](https://proceedings.mlr.press/v70/guo17a.html) fits one positive scalar by minimizing negative log likelihood over the 173 held-out claims after retrieval. Divide logits by 1.698 before softmax for v1. This preserves the winning class. Refitting is necessary after changing the classifier or evidence pipeline.

## Step 5 · Interpret errors

[experiment.py](../experiments/experiment.py) measures mean fraction of annotated papers found per evidence-bearing claim. Sentence hit means any annotated sentence matched, even within an incomplete rationale. Confusion matrices use gold rows and prediction columns in CONTRADICT, SUPPORT, NEI order. Calibration error weights the absolute accuracy–confidence gap in each equal-width bin by bin frequency.

* Of 188 evidence-bearing claims, nine missed every annotated paper. Another 82 retrieved a paper but missed the annotated sentence. Of the 97 sentence matches, 77 had the correct label.
* Of 112 NEI claims, 59 were labeled SUPPORT and 17 CONTRADICT. These cases account for 76 of 140 total classification errors.
* The official development split shares cited papers with training or calibration for 196 claims. On the other 104, accuracy was 56.73%. The corpus remains searchable in both slices.
* At the illustrative 0.80 threshold, 31 of 34 accepted predictions were correct. Only 34 of 300 claims cleared it. On unseen citations, only five of eight accepted predictions were correct. Review flags are advisory. No threshold has been validated for autonomous decisions.

## Step 6 · Test, deploy and operate

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/src:$PWD/experiments"
python -m unittest -v
INTEGRATION=1 python -m unittest -v
bash package.sh
docker compose up --build -d --wait
curl -fsS http://127.0.0.1:8077/ready
docker compose logs --tail=20 veritas
# Stop the service when finished
docker compose down
```

Without Docker, run `RUN=runs/v1 python -m uvicorn --app-dir src api:app --host 127.0.0.1 --port 8077 --no-access-log`. Use RUN=runs/v2 to test another local run. The supplied Compose bundle targets v1. Stage assets before starting the service and avoid modifying a running bundle.

The [workflow](../.github/workflows/test.yml) runs offline unit tests after dependency installation. Integration tests require local assets. Startup verifies model, index, corpus and engine hashes against the run manifest. Store the manifest in trusted storage. Hashes detect mismatches but cannot authenticate the release. The container uses a non-root account, read-only mounts and loopback binding. One inference runs per worker. Busy requests get 503 and Retry-After. Logs include latency, version, label and review status without raw claim text.

Before external traffic, add authenticated TLS ingress with request size and rate limits. Lock transitive dependencies and scan the image. Load-test representative claims and concurrent bursts. Track p95, 503 rate, class mix and review rate by version. Sample consented labels to recompute accuracy and calibration by domain. Canary an immutable image and matching bundle together. Revert both on readiness failure, quality regression or sustained latency breach. Cloud rollout, monitoring infrastructure and load testing remain open.
