# Veritas evaluation guide

[Project overview](../README.md) · [V4 diagnostics](../reports/v4-review.json) · [V5](#v5-experiment-design) · [V5B](#v5b-hard-negative-experiment) · [V6](#v6-multi-sentence-reasoning) · [V6B](#v6b-domain-specific-nli)

Sections 1–4 examine the deployed v4 model. The experiments that follow compare wider candidate lists, hard negatives, multi-sentence inference and domain adaptation on the same SciFact development set.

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

**Decision.** We kept the 0.80 default after seeing the dev curve. These selective results are descriptive and may be optimistic. On the 80 examples used to fit temperature, 21 of 23 unflagged decisions were correct at 0.80, compared with 30 of 36 at 0.75. The calibration sample is small and was used for fitting. On dev, moving from 0.75 to 0.80 sends 19 additional claims to review and catches six more mistakes. Moving from 0.80 to 0.85 adds 29 reviews for three more mistakes.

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

The wider shortlist scores every sentence in the first four papers with a supervised linear model and adds the highest ranked distinct alternatives to the original three. It recovered 21 of the 54 missing claims. This increases the candidate budget. The result measures availability, not an improvement in final accuracy or rank one. The [v5 experiment](#v5-experiment-design) compares two six-sentence lists at the same candidate budget.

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

### Out-of-fold stacking check

The historical v4 ranker scored its own fit rows for the downstream classifier. Outer validation claims were held out, but the classifier learned from potentially easier ranks than it would see at inference.

The [updated trainer](../experiments/train_ensemble.py) uses four inner citation-group folds inside each outer training partition. Each claim receives candidate scores and ordering from a ranker trained on the other three folds. A ranker fitted on the entire outer training partition serves only the outer validation claims. The final classifier likewise uses cross-fitted inputs from the 723 training claims, while the final ranker uses all 723 for calibration and inference. Temperature fitting still uses 80 separate claims.

| Training procedure | Contradiction weight | Grouped validation | SciFact dev |
|---|---:|---:|---:|
| Historical v4 | 1.4 | 543/723 (75.10%) | 202/300 (67.33%) |
| Cross-fitted, same configuration | 1.4 | 540/723 (74.69%) | — |
| Cross-fitted, selected from 24 trials | 1.2 | 546/723 (75.52%) | 201/300 (67.00%) |

At fixed settings the change cost three validation predictions. After reselection the gap persisted. The outer folds still guide configuration choice. Only the v4 classifier training path was changed. Historical v5 and v6 pipelines retain their original training procedures. The new candidate remains separate from deployed v4. [Search](../reports/v4-oof-search.json) · [Candidate](../reports/v4-oof.json)

### External transfer check

[HealthVer](https://aclanthology.org/2021.findings-emnlp.297/) provides human judgments on claim–evidence pairs. We evaluated frozen SciFact v4 and v6 once using the [pinned test CSV](https://github.com/sarrouti/HealthVer/blob/b5feab16b849e78164ef30ea4f41972ebebc42c8/data/healthver_test.csv). No weights, temperatures or thresholds were fitted to these claims.

1. Group 1,823 pairs by exact claim text (230 groups). No token-normalized claim matched SciFact train or dev. Exclude 70 claims with both supporting and refuting labels, then 74 with fewer than six distinct passages to match the wider candidate budget. This selects a narrower and potentially easier subset.
2. Map support plus optional neutral evidence to SUPPORT, refutation plus optional neutral evidence to CONTRADICT and all-neutral pools to NEI. These derived targets apply only to each supplied pool.
3. Sort passages by text, split sentences at punctuation before capitals, and index each passage as a separate untitled document. Both engines receive the same pool without labels or question metadata. Each searches that pool with its own unmodified prediction pipeline.

| Frozen model | Correct | Contradictions found | Coverage at 0.80 | Accuracy among unflagged |
|---|---:|---:|---:|---:|
| V4 | 48/86 (55.81%) | 6/22 | 28/86 (32.56%) | 17/28 (60.71%) |
| V6 | 48/86 (55.81%) | 7/22 | 22/86 (25.58%) | 12/22 (54.55%) |

V4 predicted NEI for 34 of the 58 claims with directional evidence. V6 did so for 31. V6 gained two correct predictions and lost two. The accuracy difference was 0.00 points with a 95% paired bootstrap interval of −4.44 to +5.20 points across 32 topic groups. On SciFact dev, the corresponding difference was +1.67 points (−1.64 to +4.97) across 247 citation groups. Both intervals use 10,000 group resamples with seed 42, retaining claim weighting.

This transfer test changes domain, document structure and retrieval scope. Its results cannot establish performance on newly published papers or full-corpus retrieval. Pretraining overlap is unknown. Treat this subset as used for future iterations. A future end-to-end test needs independently labeled, paper-disjoint claims and a fixed searchable corpus. [Transfer report](../reports/healthver.json) · [Paired dev report](../reports/paired-dev.json)

### Reproduce the additional checks

After reproducing v4 through v6, run these commands from the repository root with the virtual environment active. The default trainer writes a new `runs/v4-oof` and refuses to overwrite it. The v4 reproduction script explicitly uses `--legacy` to preserve the original comparison.

```bash
export PYTHONPATH=src:experiments
python experiments/train_ensemble.py
python experiments/paired_dev.py
curl -fsSL https://raw.githubusercontent.com/sarrouti/HealthVer/b5feab16b849e78164ef30ea4f41972ebebc42c8/data/healthver_test.csv -o data/healthver_test.csv
python experiments/healthver.py
```

### MiniLM inference check

[Extraction](../src/evidence.py) computes MiniLM logits once when the base and tuned models are the same object. Distinct checkpoints still run separately. For 20 local CPU requests (every 15th SciFact dev claim after one warm-up), we alternated the order of one-pass and two-pass scoring. Logits, evidence and retrieval ranks matched exactly. Median prediction time went from 210 ms to 186 ms. This small local benchmark excludes HTTP overhead and does not measure Azure latency.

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

## V5 experiment design

### 1. Compare equally sized candidate lists

The [candidate generator](../src/shortlist.py) keeps the same hybrid document retrieval as v4. Both variants fix the first three sentence IDs to the original shortlist. The control adds the next three under the old cross-encoder scoring rule. The alternative searches every sentence of the first four abstracts. It adds three distinct sentences prioritized by reciprocal paper rank, IDF-weighted query overlap with the sentence and title, position and structured section headings. Only the extra sentences need new DeBERTa scores. The [cache builder](../experiments/cache_v5.py) computes the union once per claim.

### 2. Learn relevance inside each fold

The [reranker](../src/v5.py) combines section and position features, lexical overlap, cross-encoder relevance, frozen NLI scores and the gap between a sentence’s NLI margin and the group mean. Original candidates also have frozen MiniLM scores. An indicator distinguishes missing MiniLM features for the three additional candidates. The earlier fine-tuned MiniLM outputs are excluded to prevent leakage.

A binary logistic model learns whether each sentence occurs in an annotated rationale. A second model compares annotated and unannotated sentences within the same claim using symmetric feature differences. The search tests mixing weights of 0, 0.5 and 1.5 for the pairwise component. All rankers are fitted again within each citation-grouped fold. Selection maximizes sentence hit@1 with mean reciprocal rank as the tiebreaker. A miss contributes zero to reciprocal rank.

### 3. Train and calibrate the claim classifier

The [training script](../experiments/train_v5.py) augments the original three-sentence features with NLI scores pooled over the wider list, top-sentence language cues and the relevance gap between the top two candidates. It tests an optional NLI view of the leading paper, three contradiction weights and three regularization strengths. The score is accuracy plus macro F1, with contradiction F1 as tiebreaker. Eligibility requires pooled contradiction recall of at least 60% and precision of at least 55%. The original neighboring-sentence context remains available in every configuration.

Refit the winning configuration on 723 claims, fit one temperature on 80 reserved claims and keep the existing 0.80 review cutoff. The 300 development claims have informed earlier design decisions. The comparison measures development performance and cannot establish generalization to a new corpus.

### 4. Reproduce and inspect

Run these commands from the repository root after [building v4](../README.md#build-the-v4-service). Use a fresh output directory for v5. The script stops if an existing release would be overwritten.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/src:$PWD/experiments"
bash scripts/reproduce/v5.sh
python experiments/results.py
```

For an isolated local comparison, keep v4 running on port 8077. The override uses Docker Compose 2.24.4 or newer.

```bash
bash scripts/package.sh v5
docker compose -p veritas-v5 -f deploy/compose/compose.yaml -f deploy/compose/compose.v5.yaml up --build -d --wait
python experiments/check_v5.py
python src/mlops.py sync v5
python src/mlops.py compare
```

The [benchmark](../experiments/check_v5.py) checks the verdict, document and sentence against saved predictions on every tenth dev claim after one warmup per model. It alternates model order. The timing includes local HTTP overhead. This small sequential sample does not measure concurrent throughput.

### 5. Read the results

The [four-fold comparison](../reports/v5-validation.json) favored the expanded list and the pointwise relevance model. With six candidates each, the expanded list reached 66.23% hit@1 versus 63.82% for the control across 456 evidence-bearing training claims. Adding the pairwise score reduced hit@1 to 65.79% or 65.57%. The chosen classifier used a contradiction weight of 1.0, penalty of 50 and no extra paper view. Its pooled accuracy was 75.80% and contradiction recall was 68.55%. Selection used these same folds, so those scores can be optimistic.

| SciFact dev metric | V4 | V5 |
|---|---:|---:|
| Annotated sentence first | 104/188 | 106/188 |
| Annotated sentence in first three | 134/188 | 140/188 |
| Correct verdict and first sentence | 87/188 | 89/188 |
| Correct verdict | 202/300 | 203/300 |
| Contradictions detected | 37/64 | 35/64 |
| Correct verdict on unseen citations | 64/104 | 64/104 |
| Coverage at 0.80 | 91/300 (30.33%) | 81/300 (27.00%) |
| Accuracy among accepted claims | 84/91 (92.31%) | 76/81 (93.83%) |

**Where the gains came from.** Extending the old ranking rule to six found an annotation on 145 of 188 claims. The expanded list found one on 156. This separates the effect of candidate selection from the larger budget. V5 still missed the annotation entirely on 32 claims and ranked it below first on 50. Sentence hits measure a match to any annotated sentence, which can be only part of a multi-sentence rationale.

**What changed per claim.** V5 fixed eight verdicts and lost seven. It fixed twelve top sentences and lost ten. On claim 597, v5 moved from sentence index 14 to the annotated index 6 in paper 36355784 and corrected NEI to SUPPORT. On claim 742, it moved from annotated index 8 to index 9 in paper 32159283 and lost the correct SUPPORT verdict. On claim 793, both versions cite mitoptosis instead of the annotated apoptosis evidence. V5 flags the prediction for review at 67.65% confidence.

**Release decision.** Keep v4 as champion. Resampling connected citation groups gives 95% intervals of −2.23 to +2.83 percentage points for the accuracy change and −3.87 to +6.35 points for hit@1. The [paired results](../reports/v5.json) show three more correct NEI predictions, equal support counts and two fewer correct contradictions. V5 also sends ten more claims to review. The [unseen-citation audit](../reports/v5-audit.json) shows no accuracy gain. The next experiment should target the 50 ranking misses with hard negatives from the same paper, train only on training-fold examples and evaluate on fresh claims before promotion.

**Serving cost.** Both versions matched all 30 saved verdicts and top document/sentence pairs in the [local Docker benchmark](../reports/v5-loopback.json). Median latency increased from 679 to 869 ms and p95 from 1,249 to 1,367 ms.

After syncing v5, run `python src/mlops.py register v5`. Use the returned registry number in `python src/mlops.py verify NUMBER` to check packaged predictions, then run `python src/mlops.py compare` to inspect the champion alias. Registration and verification leave the serving default unchanged.

## V5B hard-negative experiment

### 1. Keep retrieval fixed

Reuse v5's six candidates, DeBERTa scores and context. The [cache builder](../experiments/cache_v5b.py) saves MiniLM's CLS state immediately after the last attention operation. Before saving, it checks that passing each state through the remaining block reproduces the original cross-encoder score. Candidate IDs, claim and sentence text, model and source hashes guard against stale or misaligned states.

### 2. Mine within each training fold

Fit the v5 relevance model on the training portion of each citation-grouped fold. For every shortlisted annotated sentence, [mine](../experiments/mine_v5b.py) the highest-ranked unannotated sentence from its paper when available, then the strongest remaining rival for that claim. Exclude all annotated sentences from the negative pool. Skip claims with no positive or no rival. An unannotated sentence may still be relevant, so this supervision is noisy. The final fit produced 1,225 pairs from 383 claims, including 1,019 same-paper pairs and 437 pairs from contradiction claims.

### 3. Train the ranker and classifier

Fine-tune the [last MiniLM feed-forward sublayer, pooler and classifier](../src/hard_block.py) for three epochs with AdamW, a learning rate of 0.00005 and batches of 32. The pairwise loss is `softplus(score_negative - score_positive)`, weighted 1.5× on contradiction claims. An additional linear model learns pair preferences from lexical features, NLI, negation and changes in direction. Center both scores within each claim. The selected model adds 0.10 times the adapted score and 0.25 times the linear score to the original v5 relevance log-odds.

[Grouped selection](../reports/v5b-validation.json) maximizes hit@1 and breaks ties by mean reciprocal rank. The chosen hard-negative variant scored 303/456 versus 302/456 for v5 and the best random control. Across 24 claim classifiers, require at least 70% contradiction recall and 60% precision, then maximize the sum of accuracy, macro F1 and contradiction F1. The winner uses evidence disagreement features, 1.4× contradiction weight and penalty 50. Grouped accuracy was 74.97% and contradiction recall was 72.96%. These folds informed selection. Refit on 723 claims and calibrate temperature on the 80 reserved claims.

### 4. Check what changed

The [post-selection comparison](../reports/v5b-ablation.json) holds the v5B classifier settings fixed and refits it for each ranker. Frozen uses the v5 ordering. Random samples the same number of rivals per positive as hard mining. The hard run reproduced every saved dev prediction. The same 300 dev claims informed earlier experiments and are not an independent test set.

| Ranker with v5B classifier | First hit | Top three | Correct verdicts | Contradictions caught |
|---|---:|---:|---:|---:|
| Frozen | 106/188 | 140/188 | 201/300 | 36/64 |
| Random negatives | 108/188 | 142/188 | 202/300 | 36/64 |
| Hard negatives | 108/188 | 142/188 | 204/300 | 36/64 |

Hard mining tied random sampling on the ranking hit rates and contradiction recall. Its extra correct verdicts were one SUPPORT and one NEI. Compared with the original v5 system, v5B corrected four verdicts and lost three. It corrected three top sentences and lost one. The 95% citation-group bootstrap intervals for changes versus v5 were −1.35 to +2.04 percentage points for accuracy and −1.06 to +3.21 for hit@1.

Claim 967 gained both a correct verdict and the annotated evidence. The extra contradiction caught versus v5 was claim 674, where the annotated sentence remained sixth. Claim 793 still cites mitoptosis with the annotated sentence fourth. The 73.74% confidence triggers review. These cases illustrate why a correct label alone cannot establish evidence quality.

[V5B](../reports/v5b.json) achieved 91/188 joint first-sentence and verdict hits. At the 0.80 threshold it accepted 79/300 claims and got 73/79 right. Accuracy on [unseen citations](../reports/v5b-audit.json) fell from 64/104 to 63/104. Keep v4 as champion. It detected 37 contradictions and accepted 91 claims. A useful follow-up is to compare same-paper negatives against randomly chosen same-paper negatives across multiple seeds and fresh claims.

### 5. Reproduce locally

After the v5 run, activate the environment and run from the repository root. The training script protects an existing v5B release.

```bash
source .venv/bin/activate
bash scripts/reproduce/v5b.sh
python experiments/results.py
bash scripts/package.sh v5b
docker compose -p veritas-v5b -f deploy/compose/compose.yaml -f deploy/compose/compose.v5b.yaml up --build -d --wait
```

Open [v5B locally](http://127.0.0.1:8081/). With v4 and v5 running on 8077 and 8079, run `python experiments/check_v5.py --v5b`. Use `python src/mlops.py sync v5b` and `python src/mlops.py register v5b`, then verify the returned registry number as described above.

The [three-service benchmark](../reports/v5b-loopback.json) rotates request order after warmup. All 90 responses matched their saved verdict and top evidence IDs. On 30 claims per service, median HTTP latency was 732 ms for v4, 896 ms for v5 and 912 ms for v5B. V5B p95 was 1,633 ms. This local sample does not estimate production throughput.

## V6 multi-sentence reasoning

### 1. Build passages from the retrieved papers

V5B already reads a local window around the initial retrieval winner. V6 keeps that window and the six-sentence ranking. It adds a [passage](../src/passages.py) from the paper of the final top sentence. Select up to three ranked sentences from that paper, filling short lists with neighbors or the final sentence. Preserve source order and record zero-based sentence IDs. Selected sentences can be nonadjacent.

The [grouped search](../reports/v6-validation.json) compared that passage alone, a second paper's passage, and an overview of the highest-ranked hybrid paper. The selected overview includes its title, up to three sentences selected by lexical overlap and the final sentence. It can come from the same paper as the first passage. [DeBERTa scores each premise independently](../src/v6.py). The classifier combines those scores with v5B features, agreement and disagreement between passages, negation and direction-of-effect cues.

### 2. Select and calibrate

[Refit the ranker](../experiments/cache_v6.py) inside each of four citation-grouped training folds. Cache identical frozen NLI inputs once. The v5B control reproduced the previous grouped confusion matrix. Search 60 passage configurations plus 10 controls. Require contradiction recall at least as high as grouped v5B and precision of at least 65%. Maximize accuracy plus macro F1 plus contradiction F1. [The winner](../experiments/train_v6.py) uses both passages, interaction features, 1.8× contradiction weight and penalty 200. Grouped accuracy was 75.66% and contradiction recall was 74.84%. These folds informed model selection. Refit on 723 claims and calibrate temperature on 80 reserved claims.

### 3. Read the development results

| Metric | V5B | V6 |
|---|---:|---:|
| Correct verdicts | 204/300 | 207/300 |
| Contradictions detected | 36/64 | 38/64 |
| Contradiction precision | 61.02% | 60.32% |
| Unseen citations | 63/104 | 67/104 |
| Annotated first sentence | 108/188 | 108/188 |
| Correct verdict and annotated first sentence | 91/188 | 90/188 |
| All annotated rationales require multiple sentences | 4/10 | 4/10 |
| Correct among accepted at 0.80 | 73/79 | 81/93 |

The [paired report](../reports/v6.json) shows 14 verdicts corrected and 11 lost. Four contradictions were recovered and two lost. The citation-group bootstrap 95% intervals for the changes were −2.32 to +4.30 percentage points for accuracy and −4.55 to +10.94 for contradiction recall. Repeated work on this dev set limits generalization claims.

The matched control refits a classifier with v6's weight and penalty on v5B features alone. It got 200/300 right and detected 40/64 contradictions at 54.05% precision. Adding passage features improved accuracy and precision against that control but caught two fewer contradictions. Class weighting also changed between releases, so the recall increase over v5B cannot be attributed to passages alone.

At least one new passage contained a complete annotated rationale for 140/188 claims. Only 3/10 claims requiring multiple sentences had a complete rationale in one passage, and only one of those three received the right verdict. Coverage is measured on selected IDs before truncation. Nine of the 600 dev passage–claim pairs exceeded the 256-token input limit. Claim 793 illustrates the difference between passage coverage and first-sentence quality. Its overview includes the annotated apoptosis sentence, while the top individual sentence still describes mitoptosis. V6 flags it for review at 77.33%.

Keep v4 as champion. V6 accepted more claims at 0.80 but made 12 errors among them, up from six for v5B. The [local benchmark](../reports/v6-loopback.json) matched all 30 predictions and top evidence IDs per version and all v6 passage IDs. Median HTTP latency rose from 1.14 to 1.66 seconds. A next experiment should target missing rationale sentences and evaluate on fresh claims.

### 4. Reproduce and inspect

After reproducing v5B, run from the repository root with an unused v6 output directory.

```bash
source .venv/bin/activate
bash scripts/reproduce/v6.sh
python experiments/results.py
bash scripts/package.sh v6
docker compose -p veritas-v6 -f deploy/compose/compose.yaml -f deploy/compose/compose.v6.yaml up --build -d --wait
python experiments/check_v5.py --v6
python src/mlops.py sync v6
python src/mlops.py register v6
```

The benchmark also needs v5B on port 8081. Open [v6 locally](http://127.0.0.1:8082/) and expand each joint evidence panel to inspect the source sentences. The interface numbers sentences from one. Verify the returned MLflow registry number with `python src/mlops.py verify NUMBER`.

## V6B domain-specific NLI

### 1. Build scientific premise–claim pairs

The [state cache](../experiments/cache_v6b.py) uses DeBERTa's final attention output for the first token. The remaining feed-forward sublayer operates independently at each token and the pooler reads the first token. Verify the extracted block against original logits on every batch before training. Keep each annotated rationale together in source order, including rationales where no single sentence is sufficient. For claims labeled NEI, take the top candidate and, when different, the candidate with the strongest frozen contradiction margin. Give that second example half weight. These neutral labels are weak supervision because an annotation may be incomplete.

The full training split yields 544 support, 313 contradiction and 450 neutral examples from 723 claims. Only the training split supplies labeled examples. The [adaptation script](../experiments/adapt_v6b.py) rebuilds pairs within each citation-grouped training fold. Fine-tune DeBERTa's last feed-forward sublayer, pooler and classifier for two epochs using AdamW, learning rate 0.00002, batch size 32 and label smoothing 0.05. All preceding layers remain frozen.

### 2. Rerank the evidence and classify the claim

Keep v6's two passages. Combine the original six sentence candidates with distinct sentences from the overview, then select six. The [sentence selector](../src/v6b.py) uses frozen and adapted NLI scores, the original position, paper rank, overlap and language cues. The new first sentence can differ from the anchor of the original v6 passage. The classifier combines v6 features with pooled NLI scores from the reranked list. The [grouped search](../reports/v6b-validation.json) compares five ranking weights and 30 classifier settings. Select by hit@1 then reciprocal rank. Require at least 70% contradiction precision and 68% recall for classifier selection. Maximize accuracy plus macro F1 plus contradiction F1 plus 0.25 times contradiction precision.

The selected configuration uses no additional ranking penalty, pooled scores, 1.2× contradiction weight and regularization penalty 100. Grouped accuracy rose from 75.66% to 76.63%, precision from 67.61% to 73.03% and recall fell from 74.84% to 69.81%. These scores informed selection. Refit on the training claims, fit temperature on 80 reserved claims and compare on the same 300 dev claims used in previous iterations.

### 3. Separate evidence quality from label accuracy

| Development metric | V6 | V6B |
|---|---:|---:|
| Annotated sentence first | 108/188 | 112/188 |
| Annotated sentence among first three | 142/188 | 142/188 |
| Annotated sentence among first six | 156/188 | 155/188 |
| Correct verdict and first sentence | 90/188 | 93/188 |
| Correct verdict | 207/300 | 205/300 |
| Contradiction precision | 38/63 | 35/57 |
| Contradiction recall | 38/64 | 35/64 |
| Correct verdict on unseen citations | 67/104 | 67/104 |

The [paired comparison](../reports/v6b.json) shows seven first-sentence fixes and three losses. On claim 742 the annotated sentence moved from third to first. On claim 793 it moved from fourth to second, leaving the top mitoptosis sentence incorrect. V6B removed three false contradiction calls while losing three true ones. Five verdicts were corrected and seven regressed. The 95% citation-group bootstrap intervals for changes in percentage points were −2.99 to +1.64 for accuracy, −1.08 to +5.70 for hit@1 and −2.86 to +5.57 for contradiction precision. None establishes a reliable improvement on new data.

In the [matched ablation](../reports/v6b-ablation.json), replace the adapted scores with frozen scores and refit both heads under the same settings. Frozen achieved 110 first hits, 206 correct verdicts and 62.50% contradiction precision. Adaptation added two first hits but lost one correct verdict. The precision gain over v6 cannot be credited to fine-tuning alone.

### 4. Check the review trade-off

At the 0.80 cutoff, v6B accepted 88 claims and got 82 right, including 20 of 24 contradiction calls. V6 accepted 93 and got 81 right, including 23 of 32 contradiction calls. At the [same acceptance budget](../reports/v6b-review.json) of 88 claims per model, v6 got 78 right and v6B got 82 right. Each model selects its own most confident claims. V4 remains champion. V6B is a candidate for evidence selection and review prioritization. Evaluate those uses on fresh data before deployment.

### 5. Reproduce the candidate

After reproducing v6, run from the root with an unused v6B output directory.

```bash
source .venv/bin/activate
bash scripts/reproduce/v6b.sh
python experiments/results.py
bash scripts/package.sh v6b
docker compose -p veritas-v6b -f deploy/compose/compose.yaml -f deploy/compose/compose.v6b.yaml up --build -d --wait
python experiments/check_v5.py --v6b
python src/mlops.py sync v6b
python src/mlops.py register v6b
```

The local comparison needs v6 on port 8082 and [v6B on port 8083](http://127.0.0.1:8083/). Run `python src/mlops.py verify NUMBER` with the returned version. Verification leaves the champion alias unchanged.

The [local HTTP benchmark](../reports/v6b-loopback.json) matched the saved verdict, top evidence IDs and passage IDs on 30 claims per service. Median latency increased from 1.48 seconds to 1.91 seconds. The current v6B implementation encodes the expanded candidate list a second time. The benchmark uses sequential requests and does not measure concurrent throughput.
