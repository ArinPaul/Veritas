# What v4 gets right and where it fails

[Back to README](../README.md) · [Aggregate results](../reports/v4-review.json) · [Evaluation code](../experiments/review.py)

## 1. Review workload

For each claim, take the largest temperature-scaled class probability. A score **equal to** the threshold passes. Coverage is the fraction that pass. Selective accuracy is the fraction of those predictions that match the claim label. NEI is a prediction and can pass, too. Accuracy says nothing about whether the displayed sentence proves the verdict.

![V4 selective accuracy plotted against coverage](../web/coverage.svg)

| Cutoff | Unflagged / 300 | Coverage | Accuracy among unflagged | Reviews | Unflagged errors |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 300 | 100.0% | 67.3% | 0 | 98 |
| 0.60 | 204 | 68.0% | 76.5% | 96 | 48 |
| 0.70 | 149 | 49.7% | 83.9% | 151 | 24 |
| 0.75 | 110 | 36.7% | 88.2% | 190 | 13 |
| **0.80** | **91** | **30.3%** | **92.3%** | **209** | **7** |
| 0.85 | 62 | 20.7% | 93.5% | 238 | 4 |
| 0.90 | 36 | 12.0% | 94.4% | 264 | 2 |

**Decision.** Keep the existing 0.80 default for a conservative research demo. On the 80 examples used to fit temperature, 21 of 23 unflagged decisions were correct at 0.80, compared with 30 of 36 at 0.75. The calibration sample is small and was used for fitting. On dev, moving from 0.75 to 0.80 sends 19 additional claims to review and catches six more mistakes. Moving from 0.80 to 0.85 adds 29 reviews for three more mistakes.

If a team can review only about half its traffic, 0.70 is a plausible alternative. It saves 58 reviews per 300 claims at the cost of 17 additional unflagged errors. The current threshold is a policy choice, not a proven optimum. Nearby thresholds fluctuate with the sample. Before production, agree on a review budget and error costs, choose a cutoff on separate validation data and check it on untouched claims. No reviewer outcomes were simulated.

## 2. What does the classifier add?

The frozen DeBERTa-v3-base NLI checkpoint saw each sentence as premise and the claim as hypothesis. Its raw indices 2, 0 and 1 correspond to contradiction, support and NEI. The score cache contains three sentences and one context passage per claim. All three baselines below exclude the context passage and apply argmax without SciFact classifier fitting.

| Input and decision rule | Accuracy | Macro F1 | Contradiction precision | Contradiction recall |
|---|---:|---:|---:|---:|
| DeBERTa on first retrieval candidate | 56.00% | 0.551 | 56.67% | 53.12% |
| DeBERTa on mean logits over three candidates | 44.67% | 0.398 | 57.45% | 42.19% |
| DeBERTa on the exact v4 top sentence | 57.67% | 0.570 | 48.68% | 57.81% |
| Full v4 | **67.33%** | **0.661** | **61.67%** | **57.81%** |

The matched comparison joins by paper ID **and** sentence index after reranking. It shares the supervised v4 selector. The first row bypasses that selector. Compared with matched DeBERTa, v4 fixed 56 claims and regressed on 27, a net gain of 29/300 or **9.67 percentage points**. Both caught 37 of 64 contradictions. Most of the gain comes from correctly classified support claims (56 to 87), with NEI falling from 80 to 78.

The paired 95% bootstrap interval for the accuracy difference is +4.0 to +15.7 points (10,000 claim draws, seed 42). Related claims can share citations, so independent claim resampling may understate uncertainty. V4 also sees context, other candidates, MiniLM scores and language cues. The difference cannot be attributed to the trained classifier alone.

## 3. Where evidence disappears

Only 188 development claims have annotated evidence. The reported **94.10% document recall@10** averages the fraction of annotated papers found for each claim. The following funnel counts claims with *at least one* match, which differs for multi-paper claims.

| Stage | Remaining | Lost at this step |
|---|---:|---:|
| Annotated claims | 188 | — |
| Any annotated paper in top ten | 179 | 9 |
| Any annotated paper in first four papers searched for sentences | 168 | 11 |
| Any annotated sentence among three candidates | 134 | 34 |
| Annotated sentence at rank one | 104 | 30 |

A perfect reranker restricted to these three candidates could reach at most 71.28% sentence hit@1. A hit means matching one annotated index. It may be only part of a multi-sentence rationale.

### Two offline changes tested

| Candidate experiment | Grouped validation / 456 | Dev / 188 |
|---|---:|---:|
| Released v4 hit@1 | 281 (61.62%) | 104 (55.32%) |
| Enriched reranker hit@1 | 284 (62.28%) | 105 (55.85%) |
| Released v4 hit@3 | 339 (74.34%) | 134 (71.28%) |
| Lexical model alone hit@3 | 331 (72.59%) | 133 (70.74%) |
| Union of v4 and up to three extra sentences, hit@6 | 385 (84.43%) | 155 (82.45%) |

Each grouped fold trains the experimental heads only on the other folds. Final dev evaluation fits on the 723 training-pool claims. The enriched ranker adds lexical overlap, position, structured section headings and numeric cues to the v4 features. It gained four dev hits and lost three. That is too small a change to justify replacing v4.

The wider shortlist scores every sentence in the first four papers with a supervised linear model and adds the highest ranked distinct alternatives to the original three. It recovered 21 of the 54 missing claims. This increases the candidate budget. The result measures availability, not an improvement in final accuracy or rank one. The next controlled test should compare six candidates from the original scoring rule against six from the expanded shortlist, rerank both, refit the claim head, recalibrate and benchmark latency. The served release remains unchanged.

## 4. Why validation looks better

The selected configuration scored **543/723 (75.10%)** in four citation-grouped folds and **202/300 (67.33%)** on dev. Replaying the folds reproduces the selected confusion matrix exactly. Fold accuracies were 80.66%, 71.82%, 72.38% and 75.56%. The same pooled validation scores helped choose among 24 configurations, so selection optimism is possible. These are not nested CV estimates.

| Group | Grouped validation accuracy | Dev accuracy |
|---|---:|---:|
| Top sentence matched | 243/281 (86.48%) | 87/104 (83.65%) |
| Gold sentence present but ranked lower | 40/58 (68.97%) | 14/30 (46.67%) |
| No gold sentence among three | 53/117 (45.30%) | 23/54 (42.59%) |
| NEI | 207/267 (77.53%) | 78/112 (69.64%) |

- Reweighting CV class recalls by dev label frequencies gives **75.15%**. Label mix explains little.
- Reweighting CV accuracy within each evidence group by dev group frequencies gives **73.97%**. The evidence mix accounts descriptively for 1.13 points of the 7.77-point gap. Another 6.64 points remain within groups. The largest rate drop is among claims where the correct sentence was available but ranked lower. NEI contributes about 2.95 points of the overall gap because it is common.
- The [citation audit](../reports/v4-audit.json) shows 64/104 correct for dev claims with unseen citations and 138/196 for those sharing citations with the split training data. That overlap makes the dev distribution different from grouped validation and does not establish causation.

The two reweightings are separate diagnostics. They should not be added together. With small subgroups, model selection and prior development-set inspection, a new paper-disjoint evaluation is needed to estimate generalization.

## Reproduce

Run from the repository root after [building v4](../README.md#build-the-v4-service). No new transformer training is needed when the feature caches are present.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/src:$PWD/experiments"
python experiments/review.py
python experiments/coverage_plot.py
python -m unittest tests.test_review
```

The script checks cache source hashes, prediction alignment, v4 replay and grouped confusion counts before writing aggregate results. The chart samples thresholds from 0.00 to 1.00 in steps of 0.01. Zero accepted claims have undefined accuracy and are omitted from the plot.
