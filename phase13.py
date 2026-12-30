"""Fit on train, select by grouped validation, calibrate once, then evaluate."""
import json
import shutil
import time
from pathlib import Path

import numpy as np

from engine import LABELS, NLI, calibrate, digest, gold, rows, split
from experiment import arrays, scores
from fusion import artifacts, decide, fit_linear, pool, rank, sentence_features

BASE = Path("runs/v1")
OUT = Path("runs/v2")


def cached(name, data):
    records = rows(f"runs/{name}-{digest('evidence.py')[:12]}.jsonl")
    if [r["id"] for r in records] != [r["id"] for r in data]:
        raise ValueError(f"Incomplete or stale {name} cache")
    return list(zip(records, data))


def partition(held):
    validation = [p for p in held if min(p[1]["cited_doc_ids"]) % 2 == 0]
    papers = {i for _, row in validation for i in row["cited_doc_ids"]}
    calibration = [p for p in held if papers.isdisjoint(p[1]["cited_doc_ids"])]
    return validation, calibration


def fit(data):
    features, hits = [], []
    for record, row in data:
        for c in record["candidates"]:
            groups = row["evidence"].get(c["doc"], [])
            hits.append(int(any(c["sentence"] in g["sentences"] for g in groups)))
            features.append(sentence_features(c))
    ranker = fit_linear(features, hits)
    print("Sentence labels", sum(hits), "positive", len(hits)-sum(hits), "negative")
    y = [LABELS.index(gold(row)) for _, row in data]
    variants = {"rerank": dict(ranker=ranker, head=None, count=1)}
    for count in [1, 3]:
        x = [pool(*rank(ranker, r), count) for r, _ in data]
        for penalty in [20, 200]:
            variants[f"top{count}_ridge{penalty}"] = dict(
                ranker=ranker, head=fit_linear(x, y, penalty), count=count)
    return variants


def predict(config, data):
    predictions = []
    for record, row in data:
        start = time.perf_counter()
        logits, candidates = decide(config, record)
        c = candidates[0]
        predictions.append(dict(id=row["id"], target=LABELS.index(gold(row)),
                                logits=logits.tolist(), doc=c["doc"], sentence=c["sentence"],
                                ranks=record["ranks"], ms=record["ms"]+1000*(time.perf_counter()-start)))
    return predictions


def metrics(pred, data, temperature=1):
    return scores(pred, [r for _, r in data], temperature)


def select(fit_data, validation):
    variants = fit(fit_data)
    results = {}
    baseline = {r["id"]: r for r in rows(BASE/"calibration.jsonl")}
    results["v1"] = metrics([baseline[r["id"]] for _, r in validation], validation)
    for name, config in variants.items():
        results[name] = metrics(predict(config, validation), validation)
    for name, result in results.items():
        print(name, result["accuracy"], result["macro_f1"], result["sentence_hit_at_1"])
    winner = max(variants, key=lambda k: (results[k]["accuracy"], results[k]["macro_f1"]))
    return winner, variants[winner], results


def paired(pred):
    old = rows(BASE/"dev.jsonl")
    if [r["id"] for r in old] != [r["id"] for r in pred]:
        raise ValueError("Baseline alignment failed")
    before, y = arrays(old)
    after, target = arrays(pred)
    np.testing.assert_array_equal(y, target)
    delta = (after.argmax(1) == y).astype(float) - (before.argmax(1) == y)
    draws = np.random.default_rng(42).choice(delta, size=(10000, len(y))).mean(1)
    return dict(fixed=int(sum(delta > 0)), regressed=int(sum(delta < 0)),
                accuracy_delta=delta.mean(), claim_bootstrap_95=np.quantile(draws, [.025, .975]).tolist())


def main():
    train, held = split()
    validation, calibration = partition(cached("held", held))
    name, config, table = select(cached("fit", train), validation)
    cal = predict(config, calibration)
    temp = calibrate(*arrays(cal))
    dev = cached("dev", rows("data/claims_dev.jsonl"))
    pred = predict(config, dev)
    OUT.mkdir(exist_ok=False)
    for file in ["model.safetensors", "config.json", "tokenizer_config.json",
                 "tokenizer.json", "special_tokens_map.json", "merges.txt", "vocab.json"]:
        shutil.copy2(BASE/file, OUT/file)
    for filename, records in [("dev", pred), ("calibration", cal)]:
        (OUT/f"{filename}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))
    (OUT/"heads.json").write_text(json.dumps(config, allow_nan=False))
    report = dict(architecture="fusion", selected=name, validation=table,
                  split_sizes=[len(train), len(validation), len(calibration), len(dev)],
                  temperature=temp, labels=LABELS, files=artifacts(OUT), base=NLI.name,
                  train=digest("data/claims_train.jsonl"), dev=digest("data/claims_dev.jsonl"),
                  raw=metrics(pred, dev), scaled=metrics(pred, dev, temp), paired=paired(pred))
    content = json.dumps(report, indent=2, allow_nan=False)+"\n"
    (OUT/"release.json").write_text(content)
    Path("reports/v2.json").write_text(content)
    print(name, report["scaled"], report["paired"])


if __name__ == "__main__":
    main()
