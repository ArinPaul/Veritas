"""SciFact candidate scoring using DeBERTa and MiniLM."""
from pathlib import Path
import torch

from engine import load, pairs

STRONG = Path("models/6f5cf0a2b59cabb106aca4c287eed12e357e90eb")


def verifier():
    model = load(STRONG)
    labels = model[1].config.id2label
    if [labels[i] for i in [2, 0, 1]] != ["contradiction", "entailment", "neutral"]:
        raise ValueError("Unexpected DeBERTa label mapping")
    return model


def premises(docs, record):
    texts = [docs[c["doc"]]["abstract"][c["sentence"]] for c in record["candidates"]]
    first = record["candidates"][0]
    doc = docs[first["doc"]]
    i = first["sentence"]
    context = doc["title"] + ". " + " ".join(doc["abstract"][max(0,i-1):i+2])
    return texts + [context]


@torch.inference_mode()
def score(model, contexts, claims):
    return pairs(model, contexts, claims)[:, [2, 0, 1]].cpu().tolist()
