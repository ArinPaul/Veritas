import argparse
import json
import time
from pathlib import Path

import numpy as np

from engine import (Engine, LABELS, NLI, build, calibrate, digest, fingerprint,
                    gold, nll, probabilities, rows, split, train)


def collect(engine, dataset, path):
    with path.open("w") as file:
        for row in dataset:
            start = time.perf_counter()
            logits, evidence, ranks = engine.predict(row["claim"])
            result = dict(id=row["id"], target=LABELS.index(gold(row)), logits=logits.tolist(),
                          doc=evidence["doc_id"], sentence=evidence["sentence_id"],
                          ranks=ranks, ms=1000*(time.perf_counter()-start))
            print(json.dumps(result), file=file, flush=True)


def arrays(records):
    return np.array([r["logits"] for r in records]), np.array([r["target"] for r in records])


def scores(records, dataset, temp):
    x, y = arrays(records)
    p = probabilities(x, temp)
    pred = p.argmax(1)
    confidence = p.max(1)
    correct = pred == y
    cm = np.zeros((3, 3), dtype=int)
    np.add.at(cm, (y, pred), 1)
    bins = np.minimum((confidence * 10).astype(int), 9)
    ece = sum(abs((confidence-correct)[bins == b].sum()) for b in range(10))/len(y)
    positives = [(r, d["evidence"]) for r, d in zip(records, dataset, strict=True) if d["evidence"]]
    recall = {mode: np.mean([len(set(r["ranks"][mode]) & set(g))/len(g)
                             for r, g in positives]) for mode in ("bm25", "dense", "hybrid")}
    hits = [any(r["sentence"] in group["sentences"] for group in g.get(r["doc"], []))
            for r, g in positives]
    selected = confidence >= .8
    return dict(n=len(y), accuracy=correct.mean(), confusion=cm.tolist(),
                macro_f1=np.mean(2*cm.diagonal()/np.maximum(1, cm.sum(0)+cm.sum(1))),
                evidence_claims=len(hits), recall_at_10=recall, sentence_hit_at_1=np.mean(hits),
                nll=nll(p, y), ece10=ece, brier=np.mean(((p-np.eye(3)[y])**2).sum(1)),
                coverage_at_80=selected.mean(),
                accuracy_at_80=correct[selected].mean() if selected.any() else None,
                p95_ms=(np.percentile([r["ms"] for r in records], 95)
                        if all(r["ms"] is not None for r in records) else None))


def evaluate(out):
    engine = Engine(out)
    collect(engine, split()[1], out/"calibration.jsonl")
    temp = calibrate(*arrays(rows(out/"calibration.jsonl")))
    dev = rows("data/claims_dev.jsonl")
    collect(engine, dev, out/"dev.jsonl")
    records = rows(out/"dev.jsonl")
    report = dict(temperature=temp, raw=scores(records, dev, 1), scaled=scores(records, dev, temp),
                  labels=LABELS, files=fingerprint(out), base=NLI.name,
                  train=digest("data/claims_train.jsonl"), dev=digest("data/claims_dev.jsonl"))
    content = json.dumps(report, indent=2, allow_nan=False)
    print(content)
    (out/"release.json").write_text(content+"\n")
    Path("reports").mkdir(exist_ok=True)
    Path(f"reports/{out.name}.json").write_text(content+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["build", "train", "evaluate"])
    parser.add_argument("--run", type=Path, default=Path("runs/v1"))
    args = parser.parse_args()
    if args.action == "build":
        build()
    elif args.action == "train":
        train(args.run)
    else:
        evaluate(args.run)
