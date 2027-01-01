"""Compare v6 and v6B at the release cutoff and identical acceptance budgets."""
import json
from pathlib import Path

import numpy as np

from engine import probabilities, rows
from experiment import arrays
from train_v5 import write


def review(records,temperature):
    x,y = arrays(records)
    p = probabilities(x,temperature)
    pred = p.argmax(1)
    order = np.argsort(-p.max(1),kind="stable")
    def point(ids):
        correct = pred[ids]==y[ids]
        calls = pred[ids]==0
        return dict(accepted=len(ids),correct=int(correct.sum()),
                    contradictions=int(calls.sum()),true_contradictions=int((correct&calls).sum()))
    accepted = order[p[order].max(1)>=.8]
    return dict(cutoff=point(accepted),by_count=[point(order[:n]) for n in range(1,len(y)+1)])


def main():
    result = {}
    claims = rows("data/claims_dev.jsonl")
    for name in ("v6","v6b"):
        records = rows(f"runs/{name}/dev.jsonl")
        if [r["id"] for r in records]!=[r["id"] for r in claims]:
            raise ValueError("Mismatched dev claims")
        release = json.loads(Path(f"runs/{name}/release.json").read_text())
        result[name] = review(records,release["temperature"])
    # Show fixed coverage at the two models' operating points and regular 10% steps.
    budgets = sorted({r["cutoff"]["accepted"] for r in result.values()} |
                     {round(i*len(claims)/10) for i in range(1,11)})
    for values in result.values():
        values["by_count"] = [values["by_count"][n-1] for n in budgets]
    write(Path("reports/v6b-review.json"),result)


if __name__=="__main__":
    main()
