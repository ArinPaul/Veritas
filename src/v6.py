"""Joint sentence NLI with provenance and independent per-paper scores."""
import numpy as np
import torch

from engine import digest, probabilities
from fusion import linear
from passages import paper, passages
from reasoning import cues
from strong import score
from v5b import HardEngine, manifest as hard_manifest


def manifest(path):
    return {**hard_manifest(path), "passages.py":digest("passages.py"), "v6.py":digest("v6.py")}


def choose(views, overview, mode):
    if mode == "anchor":
        return views[:1]
    if mode == "papers":
        return views[:2]
    if mode == "overview":
        return views[:1]+[overview]
    raise ValueError("Unknown passage mode")


def context_vector(claim, selected, mode, interactions):
    """Missing second paper has a neutral prior and an explicit presence flag."""
    first = selected[0]
    a = first["scores"]
    p = probabilities(a,1.)
    x = [*a,*p]
    if mode != "anchor":
        second = selected[1] if len(selected)>1 else None
        b = second["scores"] if second else [0.,0.,0.]
        q = probabilities(b,1.) if second else np.array([0.,0.,1.])
        x.extend([*b,*q,int(second is not None),int(second is not None and
                                                    first["doc_id"]==second["doc_id"])])
        if interactions:
            x.extend([p[0]*q[0],p[1]*q[1],p[0]*q[1]+p[1]*q[0],p[2]*q[2]])
    if interactions:
        flags = cues(claim,first["text"])
        x.extend([*flags,p[0]*flags[2],p[0]*flags[5],p[1]*flags[6]])
    return x


def split_head(head, n):
    """Factor the jointly trained linear head so v5B computes its original feature block."""
    def part(section,bias):
        return {**{k:head[k][section] for k in ("weights","center","scale")}, "bias":bias}
    return part(slice(n),head["bias"]),part(slice(n,None),[0.]*len(head["bias"]))


class PassageEngine(HardEngine):
    @torch.inference_mode()
    def predict(self, claim):
        base, candidate, ranks = super().predict(claim)
        cfg = self.config
        ranked = [(c["doc_id"],c["sentence_id"]) for c in [candidate,*candidate["alternatives"]]]
        views = passages(self.docs,ranked)
        overview = paper(self.docs,self.lexical,ranks,claim) if cfg["mode"]=="overview" else None
        selected = choose(views,overview,cfg["mode"])
        values = score(self.strong,[v["text"] for v in selected],[claim]*len(selected))
        for view, logits in zip(selected,values,strict=True):
            view["scores"] = logits
        x = context_vector(claim,selected,cfg["mode"],cfg["interactions"])
        candidate["passages"] = [{k:v for k,v in item.items() if k!="scores"} for item in selected]
        return base+linear(cfg["passage_head"],x), candidate, ranks
