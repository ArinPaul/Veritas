"""Break down errors by stage and by overlap with the official training set."""
from collections import Counter
import json
from pathlib import Path
import sys

from engine import rows, split
from experiment import scores


def audit(path):
    report = json.loads((path/"release.json").read_text())
    dev = rows("data/claims_dev.jsonl")
    pred = rows(path/"dev.jsonl")
    seen = {i for part in split() for row in part for i in row["cited_doc_ids"]}
    fresh = []
    stages = Counter()
    for item, row in zip(pred, dev, strict=True):
        assert item["id"] == row["id"]
        if seen.isdisjoint(row["cited_doc_ids"]):
            fresh.append((item, row))
        gold = row["evidence"]
        correct = item["logits"].index(max(item["logits"])) == item["target"]
        if not gold:
            stage = "NEI"
        elif set(gold).isdisjoint(item["ranks"]["hybrid"]):
            stage = "missed_document"
        elif any(item["sentence"] in g["sentences"] for g in gold.get(item["doc"], [])):
            stage = "matched_sentence"
        else:
            stage = "missed_sentence"
        stages[(stage + ("_correct" if correct else "_incorrect"))] += 1
    result = dict(stages=stages, unseen_citations=scores(*zip(*fresh), report["temperature"]))
    Path(f"reports/{path.name}-audit.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result)


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
