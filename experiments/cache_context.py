from pathlib import Path
import json
import torch

from context_nli import encode_views, views
from engine import documents, nli, NLI, split, rows, digest
from phase13 import cached


def main():
    root = Path("runs/context")
    root.mkdir(exist_ok=True)
    model = nli(NLI)
    docs = documents()
    for tag, data in zip(["fit", "held", "dev"], [*split(), rows("data/claims_dev.jsonl")]):
        examples = cached(tag, data)
        chunks = []
        for start in range(0, len(data), 8):
            batch = examples[start:start+8]
            texts = [s for r, row in batch for s in views(docs, r)]
            claims = [row["claim"] for _, row in batch for _ in range(2)]
            hidden, mask, base = encode_views(model, texts, claims)
            for i, (r, row) in enumerate(batch):
                vectors = [hidden[j, :int(mask[j].sum())].cpu().half().clone() for j in (2*i, 2*i+1)]
                chunks.append((row["id"], vectors, base[2*i:2*i+2].cpu().tolist()))
        torch.save(chunks, root/f"{tag}.pt")
        print(tag, len(chunks), flush=True)
    (root/"sources.json").write_text(json.dumps({p:digest(p) for p in
        ["context_nli.py", "engine.py", "evidence.py", "data/corpus.jsonl",
         "data/claims_train.jsonl", "data/claims_dev.jsonl"]}))


if __name__ == "__main__":
    main()
