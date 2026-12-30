"""Small supervised heads on top of cached transformer outputs."""
import json
from pathlib import Path

import numpy as np
import torch

from engine import NLI, digest, fingerprint, probabilities
from evidence import Extractor


def fit_linear(x, y, penalty=50):
    """Multinomial ridge regression on standardized inputs, unpenalized intercept."""
    a = torch.tensor(np.asarray(x), dtype=torch.float64)
    labels = torch.tensor(y, dtype=torch.long)
    center = a.mean(0)
    scale = a.std(0, unbiased=False).clamp_min(1e-6)
    a = (a-center)/scale
    w = torch.zeros(a.size(1), int(labels.max())+1, dtype=a.dtype, requires_grad=True)
    b = torch.zeros(w.size(1), dtype=a.dtype, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(a @ w + b, labels, reduction="sum")
        loss = loss + penalty * w.square().sum()/2
        loss.backward()
        return loss

    opt.step(closure)
    return dict(center=center.tolist(), scale=scale.tolist(), weights=w.tolist(), bias=b.tolist())


def linear(head, x):
    a = (np.asarray(x)-head["center"])/head["scale"]
    return np.einsum("...i,ij->...j", a, head["weights"]) + head["bias"]


def sentence_features(c):
    return c["features"] + c["base"] + [max(c["base"][:2]) - c["base"][2]]


def rank(head, record):
    candidates = record["candidates"]
    logits = linear(head, [sentence_features(c) for c in candidates])
    relevance = logits[:, 1] - logits[:, 0]
    order = np.argsort(-relevance)
    return [candidates[i] for i in order], relevance[order]


def pool(ranked, relevance, count):
    weights = probabilities(relevance[:count], 1)
    signals = np.array([c["base"] + c["tuned"] for c in ranked[:count]])
    mean = (weights[:, None] * signals).sum(0)
    features = [relevance[0], *ranked[0]["features"][1:4], ranked[0]["features"][-1],
                *signals[0]]
    if count > 1:
        features.extend([*mean, *signals.max(0), relevance[1]])
    return features


def decide(config, record):
    ranked, relevance = rank(config["ranker"], record)
    count = config["count"]
    if config["head"] is None:
        logits = np.asarray(ranked[0]["tuned"])
    else:
        logits = linear(config["head"], pool(ranked, relevance, count))
    return logits, ranked[:count]


def artifacts(path):
    extra = [Path("evidence.py"), Path("fusion.py"), path/"heads.json",
             *(NLI/name for name in ("model.safetensors", "config.json",
                                     "tokenizer.json", "tokenizer_config.json"))]
    return {**fingerprint(path), **{str(f): digest(f) for f in extra}}


class FusionEngine(Extractor):
    def __init__(self, path):
        super().__init__(path)
        self.config = json.loads((path/"heads.json").read_text())

    def predict(self, claim):
        record = self.extract(claim)
        logits, ranked = decide(self.config, record)
        evidence = []
        for c in ranked:
            doc = self.docs[c["doc"]]
            evidence.append(dict(doc_id=c["doc"], sentence_id=c["sentence"],
                                 title=doc["title"], text=doc["abstract"][c["sentence"]]))
        return logits, {**evidence[0], "alternatives": evidence[1:]}, record["ranks"]
