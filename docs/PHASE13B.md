# Phase 13B · Finding contradictions in scientific claims

[Live API](http://127.0.0.1:8077/docs) · [v4 report](../reports/v4.json) · [Grouped validation](../reports/v4-search.json) · [Error audit](../reports/v4-audit.json) · [Serving benchmark](../reports/v4-loopback.json)

## 1. Establish the baseline

Start with the confusion matrix in [v2](../reports/v2.json). Rows represent gold labels and columns represent predictions. Of 64 contradictions, 24 were detected, 17 were called SUPPORT and 23 were called NEI. The goal is to recover misses while controlling false accusations of contradiction.

| Development metric | v2 | v3 experiment | v4 deployed |
|---|---:|---:|---:|
| Accuracy | 65.67% | 64.00% | 67.33% |
| Macro F1 | 0.617 | 0.601 | 0.661 |
| Contradiction precision | 57.14% | 53.49% | 61.67% |
| Contradiction recall | 37.50% | 35.94% | 57.81% |
| Contradiction F1 | 0.453 | 0.430 | 0.597 |

Precision asks how many predicted contradictions were correct (37 of 60). Recall asks how many annotated contradictions the model found (37 of 64). Inspect both because a classifier can increase recall by predicting contradiction more often.

## 2. Separate selection, calibration and evaluation

Use the existing 630 fitting and 93 validation claims for a new 723-claim training pool. Keep the other 80 claims for temperature scaling. In [phase13b.py](../experiments/phase13b.py), group claims into connected components by cited paper ID. If A shares a citation with B and B shares one with C, all three stay together. Balance four folds by component size. Refit supervised components within each fold. Pool the held-out predictions for each configuration.

The 300 official development claims informed previous error analysis, including the decision to try a second model after v3. Treat these as development results. Validation scores are also optimistic for the selected configuration. Reserve a fresh evaluation set for future claims of generalization.

## 3. Understand the unsuccessful experiment

[cache_context.py](../experiments/cache_context.py) encodes a sentence and a second view containing title and neighboring sentences. [reasoning.py](../src/reasoning.py) exposes the last MiniLM feed-forward block and classifier. Fine-tune them on SciFact for three epochs with AdamW, learning rate 0.00003, batch size 48, seed 42. Freeze attention and earlier layers to reuse their representations.

The [24-way comparison](../reports/v3-search.json) varied explicit window features, language cues, contradiction weight and neural blending. Both views entered block training, even when only a sentence was used at inference. The [selected v3](../reports/v3.json) lost five correct predictions relative to v2. Its temperature and scores are archived for analysis. It was never promoted to the API.

## 4. Compare a stronger NLI model

V4 keeps the hybrid candidate generator, uses original frozen MiniLM scores and adds [DeBERTa-v3-base NLI](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli). The v1 tuned logits in the old cache are ignored because v1 trained on some of the new validation folds. [strong.py](../src/strong.py) maps DeBERTa's output indices 2, 0, 1 to CONTRADICT, SUPPORT, NEI.

Score each of the three candidate sentences. Separately score the title and previous, current and following sentences around the first retrieval candidate. The prompt pair is truncated at 256 tokens. This context can come from a different paper than the top reranked candidate, so the API includes its document ID.

[ensemble.py](../src/ensemble.py) builds a supervised sentence ranker and a claim classifier using relevance, NLI, negation, directional language and numeric mismatch. These language cues are fallible inputs to a learned model. For example, an increase in an inhibitor can reduce an outcome. A keyword alone cannot settle that relationship.

[train_ensemble.py](../experiments/train_ensemble.py) compares 24 configurations. Selection requires at least 60% contradiction recall and 55% precision on pooled validation predictions, then maximizes accuracy plus half the contradiction F1. The winning 1.4× weight makes a contradiction example contribute 40% more cross-entropy than a support or NEI example. Both transformer backbones stay frozen in v4. Training updates the two supervised heads.

| Grouped validation ablation | Accuracy | Contradiction recall | Contradiction precision |
|---|---:|---:|---:|
| Sentence scores, weight 1.0 | 72.61% | 59.12% | 71.21% |
| Add neighboring context | 74.97% | 63.52% | 74.26% |
| Add language cues | 74.83% | 64.15% | 77.27% |
| Raise contradiction weight to 1.4 | 75.10% | 70.44% | 70.89% |

## 5. Audit the trade-offs

Fit the selected model on 723 claims and calibrate its logits with temperature 1.135 on the 80 reserved claims. On development data, 28 former errors were corrected and 23 former successes were lost. Correct counts changed by +13 contradictions, −5 support and −3 NEI. False contradiction predictions rose from 18 to 23. Of 27 missed contradictions, 22 became NEI and five SUPPORT.

The paired 10,000-draw claim bootstrap gives a 95% interval of −3.0 to +6.3 points for accuracy change and +7.8 to +32.8 points for contradiction recall change. Related claims may be correlated. These estimates do not correct for repeated use of development data. On the 104 claims whose cited papers were absent from training and calibration, accuracy was unchanged at 64/104 and contradiction detection rose from 5/17 to 10/17.

Sentence hit rate slipped from 105/188 in v2 to 104/188 in v4. Expected calibration error rose from 0.062 to 0.069 versus v2. At 80% confidence, 84 of 91 predictions were correct. Keep review enabled. Confidence is model output, not a guarantee of correctness.

## 6. Reproduce locally

Start with v2 and the cached features from [Phase 13](PHASE13.md). On a clean checkout, complete the v1 setup, training and evaluation, then run the Phase 13 commands through its training step. Use Python 3.12. Training scripts refuse to overwrite existing release directories. Rebuild caches when inputs, source or weights change.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/src:$PWD/experiments"
# Optional historical experiment
python experiments/cache_context.py
python experiments/phase13b.py
python experiments/release13b.py

# Winning pipeline
bash deberta.sh
python experiments/cache_strong.py
python experiments/train_ensemble.py
python experiments/audit.py runs/v4
RUN=runs/v4 INTEGRATION=1 python -m unittest -v
bash package-v4.sh
docker compose -f compose.yaml -f compose.v4.yaml up --build -d --wait
python experiments/check_v4.py
```

For rollback, with the v2 bundle present, run `docker compose -f compose.yaml -f compose.v2.yaml up --build -d --wait`. The default Compose file alone starts v1.

## 7. Inspect an individual prediction

In POST /verify, try SciFact claim 1339.

```json
{"claim":"Ultrasound guidance significantly raises the number of traumatic procedures when attempting needle insertion."}
```

The local release returned CONTRADICT at 87.73%. The tenth sentence of paper 15482274 reports a reduction in risk where the claim asserts an increase. See the [matched DeBERTa comparison and review policy](evaluation.md).

After one warm-up, 30 sequential loopback requests matched the offline labels 30/30 with a median of 555 ms and p95 of 926 ms. This measures Docker and HTTP overhead too. The older v2 measurements came from offline inference, so they cannot establish a deployment speed comparison. The next experiment should examine retrieval misses among the 22 contradictions classified as NEI before changing class weights again.
