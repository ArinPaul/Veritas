# Phase 13 · Improving evidence selection and claim accuracy

## 1. Diagnose the failure

Read [the v1 audit](../reports/v1-audit.json). On 188 claims with annotated evidence, the retriever missed every relevant paper only nine times. In another 82 cases it retrieved a relevant paper but selected the wrong sentence. On the 112 claims with insufficient evidence (NEI), it predicted a definite verdict 76 times. This motivated two changes, a supervised sentence ranker and a claim classifier that can account for weak evidence.

## 2. Preserve the evaluation boundary

Reuse the v1 NLI weights trained on 630 claims. Divide the other 173 official training claims into 93 validation and 80 calibration examples by parity of the lowest cited paper ID, excluding any calibration paper shared with validation. Use validation accuracy for model selection, with macro F1 as tie-breaker. Keep the official 300 development labels out of fitting, selection and calibration. Earlier v1 error analysis informed the design, so these are development results. A fresh test set is still needed.

## 3. Mine difficult examples

[The extractor](../src/evidence.py) computes the same hybrid top ten as v1. For efficiency, it considers the top four papers, shortlisting four sentences from each of the first two and two from each remaining paper. It combines cross-encoder score, reciprocal rank, position and lexical coverage to shortlist three sentences. Both the original NLI model and the tuned v1 model score each independently.

[The trainer](../experiments/phase13.py) matches each candidate against annotated document and sentence IDs. The resulting 378 positives and 1,512 negatives include tempting passages selected by the retrieval pipeline. Some unannotated passages may still be relevant. These are weak negatives. The extractor never receives citations or labels during inference.

## 4. Compare the heads

[The fusion code](../src/fusion.py) fits a linear relevance model on standardized retrieval, position, overlap, cross-encoder and frozen NLI features. It orders sentences by their predicted relevance log odds. A separate three-class logistic regression learns how to combine retrieval signals and both NLI models. For three candidates, it adds a relevance-weighted average and per-class maximum of the sentence logits. This aggregates predictions across sentences without assuming the sentences form a coherent paragraph. The transformer weights stay fixed during Phase 13. The tuned NLI features are in-sample for fitting the second head, which can cause overfitting. A future experiment could generate out-of-fold features.

| Variant | Correct on 93 validation claims | Macro F1 |
|---|---:|---:|
| v1 | 59 | 0.590 |
| New candidate selection and ranking with v1 verdict | 56 | 0.555 |
| Single sentence, ridge 200 | 65 | 0.651 |
| Single sentence, ridge 20 | 67 | 0.688 |
| Three sentences, ridge 200 | 67 | 0.692 |
| Three sentences, ridge 20 | 68 | 0.710 |

Ranking alone improved sentence hit rate from 47.1% to 75.0% but reduced accuracy. Learning how to turn relevance and NLI into a verdict mattered most. The additional two sentences gave just one more correct validation prediction at the winning penalty.

## 5. Check the development results

[Full metrics and selection table](../reports/v2.json) · [Error audit](../reports/v2-audit.json)

| Metric | v1 | v2 |
|---|---:|---:|
| Claim accuracy | 160/300 | 197/300 |
| Macro F1 | 0.500 | 0.617 |
| Top sentence matches any annotation | 97/188 | 105/188 |
| Correct SUPPORT | 97/124 | 92/124 |
| Correct CONTRADICT | 27/64 | 24/64 |
| Correct NEI | 36/112 | 81/112 |
| Accuracy on unseen citations | 59/104 | 64/104 |
| Expected calibration error | 0.071 | 0.062 |

V2 fixed 68 errors and regressed on 31 predictions. The net gain was 12.33 percentage points, with a paired claim bootstrap 95% interval of +6.0 to +18.7 points. Shared papers can correlate claims, so this interval may be optimistic. At the 0.80 confidence threshold, 59 of 63 accepted predictions were correct. The model still flags 79% for review. The timings in the report combine offline feature extraction with lightweight classification and exclude HTTP. Benchmark serving separately before drawing latency conclusions.

Try the old failure case in the [API](http://127.0.0.1:8077/docs).

```json
{"claim":"0-dimensional biomaterials show inductive properties."}
```

V2 returned NEI at 97.9%. Its candidates discuss organoids, which illustrates why NEI is a statement about missing evidence. The retrieved sentences cannot refute the claim.

## 6. Reproduce or roll back

Starting from the [v1 artifacts](BASELINE.md), use the following on a fresh checkout. The trainer refuses to overwrite it. Regenerate features after any change to inputs or weights. The cache filename only tracks extractor source and the trainer checks row IDs.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/src:$PWD/experiments"
python experiments/cache_features.py
python experiments/phase13.py
python experiments/audit.py runs/v2
RUN=runs/v2 INTEGRATION=1 python -m unittest -v
bash package-v2.sh
docker compose -f compose.yaml -f compose.v2.yaml up --build -d --wait
curl -fsS http://127.0.0.1:8077/ready
```

The v2 service includes the top candidate and two alternatives. With both bundles staged, restore v1 using `docker compose -f compose.yaml up --build -d --wait`. To run v2 outside Docker, use `RUN=runs/v2 python -m uvicorn --app-dir src api:app --host 127.0.0.1 --port 8077 --no-access-log` after stopping the container.

## 7. Prioritize the next experiment

Contradiction recall is only 37.5%. Review false NEI predictions for missing context, negation and numerical comparisons. Test adjacent-sentence context and class weighting with grouped cross-validation inside training. Track per-class recall as well as accuracy. Keep a fresh evaluation set for any subsequent release decision.
