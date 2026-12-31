"""Compute an independent NLI view of the highest-ranked hybrid paper."""
import json
from engine import BM25, digest, documents, rows, split
from strong import verifier, score
from paper_view import paper_view
from cache_v5 import ROOT, batches, save
from phase13 import cached


def main():
    ROOT.mkdir(exist_ok=True)
    docs = documents()
    lexical = BM25(docs)
    model = verifier()
    files = ["paper_view.py", "experiments/cache_paper.py"]
    for tag, data in zip(["fit","held","dev"], [*split(), rows("data/claims_dev.jsonl")]):
        items = []
        work = []
        for record, row in cached(tag, data):
            item = {"id": row["id"]}
            items.append(item)
            work.append((item, paper_view(docs, lexical, record["ranks"], row["claim"]), row["claim"]))
        for i,batch in enumerate(batches(work, 8)):
            group, texts, claims = zip(*batch)
            for item, values in zip(group, score(model, list(texts), list(claims)), strict=True):
                item["paper"] = values
            if i%20==0:
                print(tag, i*8, flush=True)
        target = ROOT/f"{tag}-paper.jsonl"
        save(target, items)
        files.append(str(target))
    (ROOT/"paper-sources.json").write_text(json.dumps({f:digest(f) for f in files}, indent=2))


if __name__ == "__main__":
    main()
