"""Frozen features only. The cache contains no evidence labels."""
from pathlib import Path

import torch
from engine import RANK, digest, documents, load, rows, split
from hard_block import RankBlock, encode_cls
from train_v5 import check_sources, load as records

ROOT = Path("runs/v5b-cache")


def inputs(data, docs):
    return [(row["id"], c["doc"], c["sentence"], row["claim"],
             docs[c["doc"]]["abstract"][c["sentence"]])
            for record, row in data for c in record["expanded"]]


def signature():
    return [digest(f) for f in ("hard_block.py", "experiments/cache_v5b.py",
                                RANK/"model.safetensors", RANK/"tokenizer.json")]


def attach(tag, data, docs):
    cache = torch.load(ROOT/f"{tag}.pt", map_location="cpu", weights_only=True)
    if cache["signature"] != signature() or inputs(data, docs) != cache["keys"]:
        raise ValueError("Misaligned MiniLM states. Rebuild cache_v5b.")
    for c, state in zip((c for r,_ in data for c in r["expanded"]), cache["states"], strict=True):
        c["state"] = state
    return data


@torch.no_grad()
def main():
    check_sources()
    ROOT.mkdir(exist_ok=True)
    docs = documents()
    ranker = load(RANK)
    block = RankBlock(ranker[1]).eval()
    for tag, rows_ in zip(("fit","held","dev"), [*split(), rows("data/claims_dev.jsonl")]):
        data = records(tag, rows_, docs)
        keys = inputs(data, docs)
        order = sorted(range(len(keys)), key=lambda i: len(keys[i][3])+len(keys[i][4]))
        states = torch.empty(len(keys),ranker[1].config.hidden_size)
        for start in range(0,len(keys),32):
            idx = order[start:start+32]
            hidden, scores = encode_cls(ranker,[keys[i][3] for i in idx],[keys[i][4] for i in idx])
            torch.testing.assert_close(block(hidden), scores, atol=2e-5, rtol=1e-5)
            states[idx] = hidden.cpu()
            if start%640 == 0:
                print(tag,start,len(keys),flush=True)
        torch.save(dict(keys=keys, states=states, signature=signature()), ROOT/f"{tag}.pt")


if __name__ == "__main__":
    main()
