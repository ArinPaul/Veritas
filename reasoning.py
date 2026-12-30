"""Claim-level signals and domain adaptation of the final RoBERTa feed-forward block."""
import copy
import json
import re
from pathlib import Path

import numpy as np
import torch
from torch import nn
from safetensors.torch import load_file

from context_nli import encode_views, views
from engine import DEVICE, Engine, digest, fingerprint, tokens
from evidence import Extractor
from fusion import linear, rank

NEG = {"no", "not", "never", "without", "neither", "nor", "cannot", "none",
       "unrelated", "independent", "ineffective", "fails", "lack", "lacks"}
UP = ("increas", "elevat", "higher", "enhanc", "promot", "induc", "positiv",
      "improv", "accelerat", "upregulat", "activat", "greater", "more")
DOWN = ("decreas", "lower", "reduc", "inhibit", "suppress", "impair", "negativ",
        "attenuat", "downregulat", "prevent", "diminish", "less", "declin")


def cues(claim, premise):
    def flags(text):
        words = tokens(text)
        return (int(bool(NEG.intersection(words))),
                int(any(w.startswith(UP) for w in words)),
                int(any(w.startswith(DOWN) for w in words)))

    a, up, down = flags(claim)
    b, rise, fall = flags(premise)
    numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", claim))
    other = set(re.findall(r"\b\d+(?:\.\d+)?\b", premise))
    return [a, b, abs(a-b), up, down, up*fall+down*rise, up*rise+down*fall,
            int(bool(numbers and other and numbers.isdisjoint(other)))]


def features(ranker, record, claim, docs, context_logits, context, polarity):
    ranked, rel = rank(ranker, record)
    best = ranked[0]
    base = np.array([c["base"] for c in ranked])
    x = [*rel, *best["features"][1:4], best["features"][6], best["features"][-1],
         *base[0], *base.mean(0), *base.max(0)]
    if context:
        x.extend(context_logits)
    if polarity:
        sentence, window = views(docs, record)
        x.extend(cues(claim, sentence))
        if context:
            x.extend(cues(claim, window)[1:])
    return x, ranked


def attention(model, hidden, mask):
    layer = model.base_model.encoder.layer[-1]
    bias = (1-mask[:, None, None, :].float()) * torch.finfo(hidden.dtype).min
    return layer.attention(hidden, attention_mask=bias)[0][:, :1].contiguous()


class DomainBlock(nn.Module):
    def __init__(self, model):
        super().__init__()
        layer = model.base_model.encoder.layer[-1]
        self.intermediate = copy.deepcopy(layer.intermediate)
        self.output = copy.deepcopy(layer.output)
        self.classifier = copy.deepcopy(model.classifier)

    def forward(self, state):
        return self.classifier(self.output(self.intermediate(state), state))


def manifest(path):
    return {**fingerprint(path), **{str(p): digest(p) for p in [
        Path("reasoning.py"), Path("context_nli.py"), Path("fusion.py"),
        Path("evidence.py"), path/"heads.json", path/"domain.safetensors"]}}


class ContextEngine(Extractor):
    def __init__(self, path):
        # Reuse the frozen checkpoint for both branches of the v2 extractor.
        Engine.__init__(self, path)
        self.base = self.classifier
        self.config = json.loads((path/"heads.json").read_text())
        self.block = DomainBlock(self.base[1]).to(DEVICE)
        self.block.load_state_dict(load_file(path/"domain.safetensors"))
        self.block.eval()

    @torch.inference_mode()
    def predict(self, claim):
        config = self.config
        record = self.extract(claim)
        texts = views(self.docs, record)
        hidden, mask, logits = encode_views(self.base, texts, [claim]*2)
        state = attention(self.base[1], hidden.half().float(), mask)
        neural = self.block(state).cpu().numpy()[:1+int(config["context"])].mean(0)
        x, ranked = features(config["ranker"], record, claim, self.docs, logits[1].tolist(),
                             config["context"], config["polarity"])
        result = linear(config["head"], x) + config["mix"]*neural
        evidence = []
        for c in ranked:
            doc = self.docs[c["doc"]]
            evidence.append(dict(doc_id=c["doc"], sentence_id=c["sentence"],
                                 title=doc["title"], text=doc["abstract"][c["sentence"]]))
        return result, dict(**evidence[0], alternatives=evidence[1:],
                            context=texts[int(config["context"])]), record["ranks"]
