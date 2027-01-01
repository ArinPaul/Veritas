"""Paired differences on the reused SciFact development split."""
import json
from pathlib import Path

import numpy as np

from engine import LABELS, gold, rows
from train_v5 import grouped_interval


def compare(data, version):
    predictions = rows(f"runs/{version}/dev.jsonl")
    hits = []
    for (_, row), pred in zip(data, predictions, strict=True):
        if pred["id"] != row["id"] or LABELS[pred["target"]] != gold(row):
            raise ValueError("Claim or target mismatch")
        hits.append(int(np.argmax(pred["logits"]) == pred["target"]))
    return np.array(hits)


def main():
    data = [(None, row) for row in rows("data/claims_dev.jsonl")]
    base = compare(data, "v4")
    report = {"n": len(data), "v4_correct": int(base.sum())}
    for version in ("v6", "v4-oof"):
        hits = compare(data, version)
        delta = hits - base
        report[version] = dict(correct=int(hits.sum()), gained=int(sum(delta == 1)),
                               lost=int(sum(delta == -1)), difference=float(delta.mean()),
                               **grouped_interval(data, delta))
    content = json.dumps(report, indent=2)+"\n"
    Path("reports/paired-dev.json").write_text(content)
    print(content)


if __name__ == "__main__":
    main()
