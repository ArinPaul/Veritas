"""SciFact-adapted sentence NLI, evidence reranking and claim-level fusion."""
import numpy as np
import torch
from safetensors.torch import load_file

from engine import digest, probabilities, tokens
from fusion import linear
from reasoning import cues
from science_nli import ScientificNLI, candidates, encode
from v6 import PassageEngine, manifest as passage_manifest


def manifest(path):
    return {**passage_manifest(path),**{str(p):digest(p) for p in
            ("v6b.py","science_nli.py",path/"science.safetensors")}}


def vectors(docs,claim,keys,overview,ranks,raw,tuned):
    words = set(tokens(claim))
    output = []
    for j,((doc,i),a,b) in enumerate(zip(keys,raw,tuned,strict=True)):
        lines = docs[doc]["abstract"]
        text = lines[i]
        flags = cues(claim,text)
        overlap = len(words.intersection(tokens(text)))/max(1,len(words))
        paper_rank = 1/(1+ranks["hybrid"].index(doc))
        agreement = doc==overview["doc_id"] and i in overview["sentence_ids"]
        p,q = probabilities([a,b],1.)
        output.append([1/(1+j), int(j==0), int(j<3), int(j<6), int(agreement),
                       paper_rank, overlap, i/max(len(lines)-1,1), int(i==len(lines)-1),
                       *a,*b,1-p[2],1-q[2],max(b[:2])-b[2],*flags,
                       q[0]*flags[2],q[0]*flags[5],q[1]*flags[6],q[2]*paper_rank])
    return np.asarray(output)


def rerank(rank_head,x,blend):
    logits = linear(rank_head,x)
    prior = -np.log1p(np.arange(len(x)))
    scores = logits[:,1]-logits[:,0]+blend*prior
    order = np.argsort(-scores,kind="stable")[:6]
    return order,scores[order]


def signal(tuned,raw,order,scores,mode):
    selected = np.asarray(tuned)[order]
    p = probabilities(selected,1.)
    w = probabilities(scores,1.)
    x = [*selected[0],*(w@selected),*p.max(0),*(w@p)]
    if mode=="agreement":
        q = probabilities(np.asarray(raw)[order],1.)
        x.extend([*(p[0]*q[0]),*(p[0]-q[0]),*(w@(p*q)),
                  p[0,0]-max(p[1:,0]),float(scores[0]-scores[1])])
    return x


class ScienceEngine(PassageEngine):
    def __init__(self,path):
        super().__init__(path)
        self.science = ScientificNLI(self.strong[1]).eval()
        self.science.load_state_dict(load_file(path/"science.safetensors"))

    @torch.inference_mode()
    def predict(self,claim):
        base,candidate,ranks = super().predict(claim)
        ranked = [(c["doc_id"],c["sentence_id"]) for c in [candidate,*candidate["alternatives"]]]
        overview = candidate["passages"][1]
        keys = candidates(ranked,overview)
        texts = [self.docs[d]["abstract"][i] for d,i in keys]
        states,raw = encode(self.strong,texts,[claim]*len(texts))
        tuned = self.science(states).cpu().numpy()
        raw = raw.cpu().numpy()
        cfg = self.config
        x = vectors(self.docs,claim,keys,overview,ranks,raw,tuned)
        order,scores = rerank(cfg["science_rank"],x,cfg["prior"])
        extra = signal(tuned,raw,order,scores,cfg["signal"])
        evidence = [dict(doc_id=keys[j][0],sentence_id=keys[j][1],text=texts[j],
                         title=self.docs[keys[j][0]]["title"]) for j in order]
        result = dict(**evidence[0],alternatives=evidence[1:],context=candidate["context"],
                      passages=candidate["passages"])
        return base+linear(cfg["science_head"],extra),result,ranks
