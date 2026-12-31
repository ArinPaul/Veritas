import json
from pathlib import Path

from engine import documents, split, rows, digest
from phase13 import cached
from strong import premises, score, verifier


def main():
    model = verifier()
    docs = documents()
    for name, data in zip(["fit", "held", "dev"], [*split(), rows("data/claims_dev.jsonl")]):
        work = []
        output = []
        for index, (r, row) in enumerate(cached(name, data)):
            output.append(dict(id=row["id"], scores=[None]*4))
            for j, text in enumerate(premises(docs, r)):
                work.append((index, j, text, row["claim"]))
        work.sort(key=lambda x: len(x[2])+len(x[3]))
        for start in range(0, len(work), 12):
            batch = work[start:start+12]
            values = score(model, [b[2] for b in batch], [b[3] for b in batch])
            for (i, j, _, _), v in zip(batch, values, strict=True):
                output[i]["scores"][j] = v
            if start%240 == 0:
                print(name, start, len(work), flush=True)
        Path(f"runs/{name}-strong.jsonl").write_text("".join(json.dumps(r)+"\n" for r in output))
    files = ["strong.py", "engine.py", "evidence.py", "data/corpus.jsonl",
             "data/claims_train.jsonl", "data/claims_dev.jsonl"]
    Path("runs/strong-sources.json").write_text(json.dumps({p: digest(p) for p in files}))


if __name__ == "__main__":
    main()
