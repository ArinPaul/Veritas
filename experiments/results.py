"""Inspect checked-in SciFact metrics using only the Python standard library."""
import json
from pathlib import Path


def summarize(report):
    scores = report["scaled"]
    cm = scores["confusion"]
    idx = report["labels"].index("CONTRADICT")
    actual = sum(cm[idx])
    predicted = sum(row[idx] for row in cm)
    tp = cm[idx][idx]
    if sum(sum(row) for row in cm) != scores["n"]:
        raise ValueError("Inconsistent evaluation counts")
    return (scores["accuracy"], scores["macro_f1"], tp / max(actual, 1),
            tp / max(predicted, 1), scores["ece10"])


if __name__ == "__main__":
    print("SciFact dev   Accuracy  Macro F1  C-Recall  C-Precision  ECE")
    for version in ("v1", "v2", "v3", "v4", "v5", "v5b", "v6", "v6b"):
        path = Path(__file__).resolve().parents[1] / "reports" / f"{version}.json"
        acc, f1, recall, precision, ece = summarize(json.loads(path.read_text()))
        print(f"{version:<13} {acc:8.2%}  {f1:8.3f}  {recall:8.2%}  {precision:11.2%}  {ece:.3f}")
