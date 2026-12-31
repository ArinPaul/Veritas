"""Hard-negative reranking and contradiction features shared by training and serving."""
import numpy as np
import torch
from safetensors.torch import load_file

from engine import digest, probabilities
from ensemble import EnsembleEngine
from fusion import linear
from hard_block import RankBlock, encode_cls
from shortlist import key, pool
from strong import premises, score
from v5 import design, manifest as wide_manifest, prepare


def manifest(path):
    return {**wide_manifest(path), **{str(f):digest(f) for f in
            ["v5b.py","hard_block.py",path/"rank_block.safetensors"]}}


def signals(c):
    contra, support, neutral = probabilities(c["nli"],1.)
    f = c["features"]
    neg, flip, agree = c["cues"][2], c["cues"][5], c["cues"][6]
    return [*c["vector"], *c["cues"], contra, support, contra*(neg+flip),
            support*agree, neutral*f[2], f[2]*f[3], c["cross"]*f[0],
            c["cross"]*f[2], (1-neutral)*f[0], (1-neutral)*f[3],
            f[0]*f[3], f[2]*f[10], f[0]*f[9], f[0]*f[10]]


def augment(group, heads):
    # Center within the claim so the absolute score offset cannot shift confidence.
    average = np.mean([c["adapted"] for c in group])
    scores = linear(heads["rival"],[signals(c) for c in group])
    gaps = scores[:,1]-scores[:,0]
    return [dict(c, vector=[*c["vector"], c["adapted"]-average, gap])
            for c,gap in zip(group,gaps-gaps.mean(),strict=True)]


def blend(heads, strength, rival):
    # Extend the pointwise log-odds by strength * centered adapted score.
    p = heads["point"]
    point = dict(center=p["center"]+[0.,0.], scale=p["scale"]+[1.,1.],
                 weights=p["weights"]+[[0.,strength],[0.,rival]], bias=p["bias"])
    return dict(base=heads["base"], point=point, rival=heads["rival"])


def features(record, claim, docs, heads, contrast):
    view = dict(record, expanded=augment(record["expanded"], heads))
    x, ranked = design(view,claim,docs,heads,"expanded",0.,False)
    if contrast:
        probs = probabilities([c["nli"] for c in ranked],1.)
        opposite = [max(c["cues"][2], c["cues"][5]) for c in ranked]
        ctx = probabilities(record["scores"][3],1.)
        # Distinguish a direct contradiction from an isolated, low-ranked disagreement.
        x.extend([probs[0,0]-probs[0,1], probs[:2,0].mean(), probs[:2,1].mean(),
                  probs[0,0]*ctx[0], probs[0,1]*ctx[1],
                  max(probs[:,0]*opposite), max(probs[:,1]*opposite),
                  max(probs[:,0])*max(probs[:,1]), probs[0,0]-max(probs[1:,0])])
    return x, ranked


class HardEngine(EnsembleEngine):
    def __init__(self,path):
        super().__init__(path)
        self.block = RankBlock(self.ranker[1]).eval()
        self.block.load_state_dict(load_file(path/"rank_block.safetensors"))

    @torch.inference_mode()
    def predict(self, claim):
        record = self.extract(claim)
        choices = pool(self.docs,self.lexical,claim,record["ranks"])
        lookup = {key(c):c for c in choices}
        anchors = [lookup[key(c)] for c in record["candidates"]]
        rest = [c for c in choices if c not in anchors]
        group = anchors + sorted(rest,key=lambda c:-c["priority"])[:3]
        texts = [self.docs[d]["abstract"][i] for d,i in map(key,group)]
        states, frozen = encode_cls(self.ranker,[claim]*len(group),texts)
        adapted = self.block(states)
        scores = score(self.strong,texts,[claim]*len(group))
        context = premises(self.docs,record)[-1]
        record["scores"] = scores[:3]+score(self.strong,[context],[claim])
        for c, base, tuned, nli in zip(group,frozen.tolist(),adapted.tolist(),scores,strict=True):
            c.update(cross=base,adapted=tuned,nli=nli)
        record["expanded"] = prepare(group,record,claim,self.docs)
        x, ranked = features(record,claim,self.docs,self.config["rankers"],self.config["contrast"])
        evidence = [dict(doc_id=d,sentence_id=i,title=self.docs[d]["title"],
                         text=self.docs[d]["abstract"][i]) for d,i in map(key,ranked)]
        candidate = dict(**evidence[0],alternatives=evidence[1:],
                         context=dict(doc_id=anchors[0]["doc"],text=context))
        return linear(self.config["head"],x), candidate, record["ranks"]
