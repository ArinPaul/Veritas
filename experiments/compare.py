"""Paired comparison using the same retrieved sentences for both NLI models."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from engine import documents, nli, NLI, pairs, rows
from experiment import arrays, scores


@torch.inference_mode()
def compare(path):
    dev = rows("data/claims_dev.jsonl")
    records = rows(path/"dev.jsonl")
    assert [r["id"] for r in records] == [r["id"] for r in dev]
    model = nli(NLI)
    docs = documents()
    tuned, y = arrays(records)
    for i in range(0, len(dev), 8):
        batch = records[i:i+8]
        sentences = [docs[r["doc"]]["abstract"][r["sentence"]] for r in batch]
        logits = pairs(model, sentences, [r["claim"] for r in dev[i:i+8]])
        for r, values in zip(batch, logits.tolist()):
            r["logits"] = values
    metrics = scores(records, dev, 1)
    del metrics["p95_ms"]
    base, _ = arrays(records)
    diff = (tuned.argmax(1) == y).astype(float) - (base.argmax(1) == y)
    draws = np.random.default_rng(42).choice(diff, size=(10000, len(y))).mean(1)
    result = dict(base=metrics, accuracy_delta=diff.mean(),
                  claim_bootstrap_95=np.quantile(draws, [.025, .975]).tolist())
    Path(f"reports/{path.name}-comparison.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result)


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
