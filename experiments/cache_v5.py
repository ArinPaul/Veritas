"""Cache a union of two six-sentence lists. Score each distinct pair once."""
import json
from pathlib import Path

import torch

from engine import BM25, RANK, digest, documents, load, pairs, rows, split
from shortlist import cross_inputs, key, pool, select
from strong import score, verifier
from train_ensemble import attach

ROOT = Path("runs/v5-cache")


def batches(work, size):
    work.sort(key=lambda item: len(item[1]) + len(item[2]))
    for i in range(0, len(work), size):
        yield work[i:i+size]


def save(path, records):
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, allow_nan=False)+"\n" for r in records))
    tmp.replace(path)


@torch.inference_mode()
def main():
    ROOT.mkdir(exist_ok=True)
    sources = json.loads(Path("runs/strong-sources.json").read_text())
    if any(digest(f) != h for f,h in sources.items()):
        raise ValueError("Rebuild v4 caches")
    docs = documents()
    lexical = BM25(docs)
    cross = load(RANK)
    strong = verifier()
    for tag, data in zip(["fit","held","dev"], [*split(), rows("data/claims_dev.jsonl")]):
        inputs = attach(tag, data)
        work, groups = [], []
        for record, row in inputs:
            group = cross_inputs(pool(docs, lexical, row["claim"], record["ranks"]))
            groups.append(group)
            for c in group:
                work.append((c, row["claim"], docs[c["doc"]]["abstract"][c["sentence"]]))
        print(tag, "cross-encoder",len(work), flush=True)
        for batch in batches(work, 32):
            items, claims, texts = zip(*batch)
            values = pairs(cross, list(claims), list(texts)).flatten().tolist()
            for c, value in zip(items, values, strict=True):
                c["cross"] = value
        work, records = [], []
        for (record,row), group in zip(inputs, groups, strict=True):
            anchors = record["candidates"]
            frozen = {key(c):c["features"][-1] for c in anchors}
            choices = select(group, [frozen.get(key(c),c["cross"]) for c in group], anchors)
            old = {key(c):s for c,s in zip(record["candidates"],record["scores"][:3],strict=True)}
            if list(old) != list(map(key,choices["original"][:3])):
                raise ValueError(f"v4 retrieval mismatch on {row['id']}")
            unique = {key(c):c for group in choices.values() for c in group}
            for k,c in unique.items():
                if k in old:
                    c["nli"] = old[k]
                else:
                    work.append((c, docs[k[0]]["abstract"][k[1]], row["claim"]))
            records.append(dict(id=row["id"], **choices))
        print(tag, "new DeBERTa pairs",len(work),flush=True)
        for i,batch in enumerate(batches(work, 12)):
            items,texts,claims = zip(*batch)
            for c,value in zip(items,score(strong,list(texts),list(claims)),strict=True):
                c["nli"] = value
            if i%20==0:
                print(tag, i*12, flush=True)
        save(ROOT/f"{tag}.jsonl", records)
    files = [*sources, "shortlist.py", "experiments/cache_v5.py"]
    for tag in ("fit","held","dev"):
        files.extend([f"runs/{tag}-{digest('evidence.py')[:12]}.jsonl",
                      f"runs/{tag}-strong.jsonl", str(ROOT/f"{tag}.jsonl")])
    (ROOT/"sources.json").write_text(json.dumps({f:digest(f) for f in files}, indent=2))


if __name__ == "__main__":
    main()
