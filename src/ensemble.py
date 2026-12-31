"""Production inference and feature construction shared with grouped evaluation."""
import json
from pathlib import Path

import numpy as np
import torch

from engine import Engine, digest, fingerprint
from evidence import Extractor
from fusion import linear, sentence_features
from reasoning import cues
from strong import STRONG, premises, score, verifier


def evidence_vector(c, strong):
    contradiction, support, neutral = strong
    return sentence_features(c) + list(strong) + [max(contradiction, support)-neutral]


def design_one(ranker, record, claim, docs, context, polarity):
    candidates = record["candidates"]
    strong = np.array(record["scores"][:3])
    vectors = [evidence_vector(c, s) for c, s in zip(candidates, strong, strict=True)]
    logits = linear(ranker, vectors)
    rel = logits[:, 1]-logits[:, 0]
    order = np.argsort(-rel)
    best = candidates[order[0]]
    ranked = [candidates[i] for i in order]
    base = np.array([c["base"] for c in ranked])
    x = [*rel[order], *best["features"][1:4], best["features"][6],
         best["features"][-1], *base[0], *base.mean(0), *base.max(0),
         *strong[order[0]], *strong.mean(0), *strong.max(0)]
    if context:
        x.extend(record["scores"][3])
    if polarity:
        text = docs[best["doc"]]["abstract"][best["sentence"]]
        x.extend(cues(claim, text))
    return x, ranked


def manifest(path):
    extra = [Path(f) for f in ["evidence.py", "fusion.py", "reasoning.py",
                               "context_nli.py", "strong.py", "ensemble.py"]]
    extra.extend([path/"heads.json", *(STRONG/name for name in
        ["model.safetensors", "config.json", "tokenizer_config.json", "tokenizer.json",
         "added_tokens.json", "special_tokens_map.json"])])
    return {**fingerprint(path), **{str(f):digest(f) for f in extra}}


class EnsembleEngine(Extractor):
    def __init__(self, path):
        Engine.__init__(self, path)
        self.base = self.classifier
        self.strong = verifier()
        self.config = json.loads((path/"heads.json").read_text())

    @torch.inference_mode()
    def predict(self, claim):
        record = self.extract(claim)
        passages = premises(self.docs, record)
        use_context = self.config["context"]
        record["scores"] = score(self.strong, passages[:3], [claim]*3)
        if use_context:
            record["scores"].extend(score(self.strong, [passages[3]], [claim]))
        x, ranked = design_one(self.config["ranker"], record, claim, self.docs,
                               use_context, self.config["polarity"])
        evidence = []
        for c in ranked:
            doc = self.docs[c["doc"]]
            evidence.append(dict(doc_id=c["doc"], sentence_id=c["sentence"],
                                 title=doc["title"], text=doc["abstract"][c["sentence"]]))
        candidate = dict(**evidence[0], alternatives=evidence[1:])
        if use_context:
            candidate["context"] = dict(doc_id=record["candidates"][0]["doc"], text=passages[3])
        return linear(self.config["head"], x), candidate, record["ranks"]
