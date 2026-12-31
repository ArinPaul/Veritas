"""Reproduce v4 diagnostics from the frozen SciFact feature caches on CPU."""
import json
from collections import Counter
from pathlib import Path

import numpy as np

from layout import expected_files
from ensemble import evidence_vector
from engine import BM25, digest, documents, probabilities, rows, split, tokens
from experiment import arrays
from fusion import fit_linear, linear
from phase13 import partition
from phase13b import folds, labels, summary, weighted_head
from train_ensemble import attach, design, evaluate, train_ranker


def hit(row, doc, index):
    return any(index in g["sentences"] for g in row["evidence"].get(doc, []))


def curve(conf, correct):
    points = []
    for threshold in range(0, 101):
        keep = conf >= threshold / 100
        points.append(dict(threshold=threshold / 100, accepted=int(keep.sum()),
                           correct=int(correct[keep].sum()), coverage=float(keep.mean()),
                           accuracy=float(correct[keep].mean()) if keep.any() else None))
    return points


def baseline(record, prediction):
    # Fourth score is a passage, never a candidate sentence.
    return next(s for c, s in zip(record["candidates"], record["scores"][:3], strict=True)
                if (c["doc"], c["sentence"]) == (prediction["doc"], prediction["sentence"]))


def features(data, docs, lexical):
    """Learn a wider shortlist using only retrieval and sentence-level text features."""
    out = []
    for record, row in data:
        claim = row["claim"]
        words = set(tokens(claim))
        ids = record["ranks"]["hybrid"][:4]
        candidates = []
        for rank, doc in enumerate(ids):
            paper = docs[doc]
            abstract = paper["abstract"]
            order = lexical.candidates(claim, paper, len(abstract))
            def overlap(text):
                return sum(lexical.idf.get(w, 0) for w in sorted(words.intersection(tokens(text))))
            title = overlap(paper["title"])
            scores = [overlap(s) for s in abstract]
            for i, sentence in enumerate(abstract):
                ws = tokens(sentence)
                first = ws[0] if ws else ""
                x = [1/(1+rank), title, max(scores), scores[i], scores[i]/(1+max(scores)),
                     1/(1+order.index(i)), len(ws), i/max(len(abstract)-1, 1),
                     int(i == 0), int(i == len(abstract)-1), 1/(len(abstract)-i),
                     int(first in {"methods","background","objective","objectives","purpose"}),
                     int(first in {"result","results","conclusion","conclusions"}),
                     int(any(w.isdigit() for w in ws)), scores[i]/(10+len(ws))**.4]
                candidates.append((x, hit(row, doc, i), (doc, i)))
        out.append(candidates)
    return out


def shortlist(train, test):
    x, y, _ = zip(*(c for group in train for c in group))
    head = fit_linear(x, list(map(int, y)))
    ordered = []
    for group in test:
        logits = linear(head, [c[0] for c in group])
        ordered.append([group[i] for i in np.argsort(logits[:, 0]-logits[:, 1])])
    return ordered


def rerank(train, test, indexed):
    """Use the same three candidates as v4 with added position and section features."""
    def examples(data):
        for record, row in data:
            lookup = {key: (x, label) for x, label, key in indexed[row["id"]]}
            group = []
            for c, logits in zip(record["candidates"], record["scores"][:3], strict=True):
                extra, label = lookup[c["doc"], c["sentence"]]
                group.append((evidence_vector(c, logits) + extra, int(label)))
            yield group

    features, targets = zip(*(item for group in examples(train) for item in group))
    head = fit_linear(features, targets)
    for group in examples(test):
        x, y = zip(*group)
        logits = linear(head, x)
        yield y[np.argmax(logits[:, 1] - logits[:, 0])]


def analyze(data, predictions, widened, enriched):
    counts, correct = Counter(), Counter()
    for (record, row), pred, group, improved in zip(data, predictions, widened, enriched, strict=True):
        if pred["id"] != row["id"]:
            raise ValueError("Prediction alignment error")
        top = hit(row, pred["doc"], pred["sentence"])
        best3 = any(hit(row, c["doc"], c["sentence"]) for c in record["candidates"])
        docs = record["ranks"]["hybrid"]
        evidence = row["evidence"]
        if evidence:
            for k in (4, 10):
                counts[f"paper_at_{k}"] += int(bool(set(docs[:k]) & evidence.keys()))
            counts["enriched_at_1"] += improved
            counts["enriched_gains"] += int(improved and not top)
            counts["enriched_losses"] += int(top and not improved)
            counts["annotated"] += 1
            counts["v4_at_3"] += int(best3)
            counts["v4_at_1"] += int(top)
            existing = {(c["doc"], c["sentence"]) for c in record["candidates"]}
            extra = [item for item in group if item[2] not in existing][:3]
            counts["expanded_at_6"] += int(best3 or any(item[1] for item in extra))
            counts["lexical_at_3"] += int(any(c[1] for c in group[:3]))
        stage = "nei" if not evidence else "hit" if top else "rerank" if best3 else "absent"
        counts[stage] += 1
        correct[stage] += int(np.argmax(pred["logits"]) == pred["target"])
    return dict(counts=dict(counts), correct=dict(correct))


def compare(y, pred, other):
    delta = (pred == y).astype(int) - (other == y)
    boot = np.random.default_rng(42).choice(delta, (10000, len(y))).mean(1)
    return dict(fixed=int(sum(delta > 0)), lost=int(sum(delta < 0)),
                delta=float(delta.mean()), ci95=np.quantile(boot, [.025, .975]).tolist())


def run():
    report = json.loads(Path("runs/v4/release.json").read_text())
    sources = json.loads(Path("runs/strong-sources.json").read_text())
    for path, expected in expected_files(sources).items():
        if digest(path) != expected:
            raise ValueError(f"Stale score cache source {path}")
    docs = documents()
    lexical = BM25(docs)
    train, held = split()
    val, _ = partition(attach("held", held))
    fit = attach("fit", train) + val
    dev = attach("dev", rows("data/claims_dev.jsonl"))
    pred = rows("runs/v4/dev.jsonl")
    config = json.loads(Path("runs/v4/heads.json").read_text())
    cached = evaluate(dev, config, docs)
    if cached != pred:
        raise ValueError("Cached scores do not reproduce v4")
    x, y = arrays(pred)
    p = probabilities(x, report["temperature"])
    chosen = p.argmax(1)
    table = {"v4": summary(y, chosen)}
    for name, scores in [
        ("first_retrieved", [r["scores"][0] for r, _ in dev]),
        ("same_sentence", [baseline(r, item) for (r, _), item in zip(dev, pred, strict=True)]),
        ("mean_three", [np.mean(r["scores"][:3], axis=0) for r, _ in dev])
    ]:
        raw = np.argmax(scores, axis=1)
        table[name] = dict(summary(y, raw), paired_v4_minus_baseline=compare(y, chosen, raw))
    context, polarity, weight = report["selected"]
    cv, validation, wide, details = [], [], [], []
    indexed = {row["id"]: g for (_, row), g in
               zip(fit + dev, features(fit + dev, docs, lexical), strict=True)}
    if len(indexed) != len(fit) + len(dev):
        raise ValueError("Overlapping claim IDs")
    enriched = []
    def groups(part):
        return [indexed[row["id"]] for _, row in part]
    for part, test in folds(fit):
        ranker = train_ranker(part)
        inputs = [v[0] for v in design(part, ranker, docs, context, polarity)]
        head = weighted_head(inputs, labels(part), weight)
        fold = evaluate(test, dict(config, head=head, ranker=ranker), docs)
        logits, truth = arrays(fold)
        details.append(summary(truth, logits.argmax(1)))
        cv.extend(fold)
        validation.extend(test)
        enriched.extend(rerank(part, test, indexed))
        wide.extend(shortlist(groups(part), groups(test)))
    logits, truth = arrays(cv)
    pooled = summary(truth, logits.argmax(1))
    search = json.loads(Path("reports/v4-search.json").read_text())
    if pooled["confusion"] != search["cv"][str(tuple(report["selected"]))]["confusion"]:
        raise ValueError("Grouped CV replay differs from release")
    matrix = np.array(pooled["confusion"])
    adjusted = np.average(matrix.diagonal()/matrix.sum(1), weights=np.bincount(y))
    grouped = analyze(validation, cv, wide, enriched)
    final = analyze(dev, pred, shortlist(groups(fit), groups(dev)), rerank(fit, dev, indexed))
    stage_adjusted = sum(final["counts"][k] * n / grouped["counts"][k]
                         for k, n in grouped["correct"].items()) / len(dev)
    cal_x, cal_y = arrays(rows("runs/v4/calibration.jsonl"))
    cal_p = probabilities(cal_x, report["temperature"])
    return dict(baselines=table, curve=curve(p.max(1), chosen == y),
                calibration_curve=curve(cal_p.max(1), cal_p.argmax(1) == cal_y),
                cv=pooled, folds=details, cv_at_dev_label_mix=float(adjusted),
                cv_at_dev_stage_mix=stage_adjusted, cv_evidence=grouped, dev_evidence=final)


if __name__ == "__main__":
    result = run()
    Path("reports/v4-review.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
