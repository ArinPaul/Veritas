"""Frozen, supplied-pool transfer check. Never fit or select on this split."""
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from engine import BM25, LABELS, digest, encode, passage, probabilities, rows, tokens
from ensemble import EnsembleEngine, manifest
from train_v5 import grouped_interval
from v6 import PassageEngine, manifest as passage_manifest

SOURCE = Path("data/healthver_test.csv")
SHA = "cf457d2dcddd7a736408082d0037527884f7ca3bda06729e1da5ec9e3b135819"
TARGET = {"Supports": "SUPPORT", "Refutes": "CONTRADICT", "Neutral": "NEI"}


def cohort(records, seen):
    groups = defaultdict(list)
    for row in records:
        groups[row["claim"]].append(row)
    excluded = Counter()
    cases = []
    for claim, group in groups.items():
        labels = {TARGET[r["label"]] for r in group} - {"NEI"}
        texts = sorted({r["evidence"].strip() for r in group if r["evidence"].strip()})
        if tuple(tokens(claim)) in seen:
            excluded["overlap"] += 1
        elif len(labels) > 1:
            excluded["conflicting"] += 1
        elif len(texts) < 6:
            excluded["small_pool"] += 1
        else:
            docs = {str(i): dict(title="", abstract=re.split(r"(?<=[.!?])\s+(?=[A-Z])", t))
                    for i, t in enumerate(texts)}
            cases.append((docs, dict(claim=claim, target=next(iter(labels), "NEI"),
                                     cited_doc_ids=sorted({r["topic_ip"] for r in group}))))
    return cases, excluded


def run(version, cls, files, cases):
    path = Path("runs") / version
    release = json.loads((path/"release.json").read_text())
    if release["files"] != files(path) or release["labels"] != LABELS:
        raise ValueError("Release mismatch")
    model = cls(path)
    correct, accepted = [], []
    confusion = np.zeros((3, 3), dtype=int)
    for docs, row in cases:
        model.docs, model.keys, model.lexical = docs, list(docs), BM25(docs)
        model.vectors = encode(model.encoder, [passage(doc) for doc in docs.values()])
        logits, _, _ = model.predict(row["claim"])
        p = probabilities(logits, release["temperature"])
        y = LABELS.index(row["target"])
        confusion[y, p.argmax()] += 1
        correct.append(int(p.argmax() == y))
        accepted.append(p.max() >= .80)
    hits = np.array(correct)
    return hits, dict(heads_sha256=release["files"][str(path/"heads.json")],
                      correct=sum(correct), accuracy=float(hits.mean()), confusion=confusion.tolist(),
                      accepted=int(sum(accepted)), accepted_correct=int(hits[accepted].sum()),
                      coverage=float(np.mean(accepted)),
                      selective_accuracy=float(hits[accepted].mean()) if any(accepted) else None)


def main():
    if digest(SOURCE) != SHA:
        raise ValueError("Unexpected HealthVer split")
    seen = {tuple(tokens(r["claim"])) for split in ("train", "dev")
            for r in rows(f"data/claims_{split}.jsonl")}
    with SOURCE.open(encoding="utf-8-sig", newline="") as f:
        cases, excluded = cohort(csv.DictReader(f), seen)
    result = dict(source_sha256=SHA, labels=LABELS, n=len(cases), excluded=excluded,
                  threshold=.80, task="HealthVer test, annotated candidate pools")
    print(len(cases), excluded, flush=True)
    first, result["v4"] = run("v4", EnsembleEngine, manifest, cases)
    second, result["v6"] = run("v6", PassageEngine, passage_manifest, cases)
    delta = second-first
    result["v6_minus_v4"] = dict(gained=int(sum(delta == 1)), lost=int(sum(delta == -1)),
                                 difference=float(delta.mean()), **grouped_interval(cases, delta))
    content = json.dumps(result, indent=2, allow_nan=False)+"\n"
    Path("reports/healthver.json").write_text(content)
    print(content)


if __name__ == "__main__":
    main()
