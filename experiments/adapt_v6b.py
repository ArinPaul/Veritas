"""Domain adaptation using complete rationales and fold-local hard NEI examples."""
import copy
from collections import Counter

import numpy as np
import torch
from torch.nn import functional as F

from cache_v6b import ROOT
from engine import LABELS
from fusion import fit_linear
from review import hit
from science_nli import candidates
from v6b import vectors


def states(tag):
    data = torch.load(ROOT/f"{tag}.pt",map_location="cpu",weights_only=True)
    return dict(zip(data["keys"],data["states"],strict=True))


@torch.no_grad()
def logits(block,cache):
    keys = list(cache)
    x = torch.stack(list(cache.values()))
    outputs = torch.cat([block(batch) for batch in x.split(256)]).numpy()
    return dict(zip(keys,outputs,strict=True))


def candidate_keys(record):
    return [(record["id"],doc,(i,)) for doc,i in candidates(record["ranked"],record["paper"])]


def examples(data,frozen):
    examples = []
    for item,row in data:
        if row["evidence"]:
            seen = set()
            for doc,groups in row["evidence"].items():
                for g in groups:
                    key = (row["id"],doc,tuple(sorted(g["sentences"])))
                    if key not in seen:
                        examples.append((key,LABELS.index(g["label"]),1.))
                        seen.add(key)
        else:
            keys = candidate_keys(item)
            def margin(key):
                c,s,n = frozen[key]
                return c-max(s,n)
            # A hard NEI example is a weak neutral label, never an inverted claim.
            hard = max(keys,key=margin)
            examples.append((keys[0],2,1.))
            if hard!=keys[0]:
                examples.append((hard,2,.5))
    return examples


def adapt(initial,data,cache,frozen):
    torch.manual_seed(42)
    samples = examples(data,frozen)
    x = torch.stack([cache[k] for k,_,_ in samples])
    y = torch.tensor([target for _,target,_ in samples])
    w = torch.tensor([weight for _,_,weight in samples])
    model = copy.deepcopy(initial).train()
    opt = torch.optim.AdamW(model.parameters(),lr=2e-5)
    for _ in range(2):
        for idx in torch.randperm(len(samples)).split(32):
            loss = F.cross_entropy(model(x[idx]),y[idx],reduction="none",label_smoothing=.05)
            opt.zero_grad()
            (loss*w[idx]).mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
    return model.eval(),dict(Counter(LABELS[label] for _,label,_ in samples))


def groups(data,docs,raw,tuned):
    result = []
    for item,row in data:
        ids = candidate_keys(item)
        keys = [(doc,idx[0]) for _,doc,idx in ids]
        a,b = [np.stack([source[k] for k in ids]) for source in (raw,tuned)]
        x = vectors(docs,row["claim"],keys,item["paper"],item["ranks"],a,b)
        result.append((keys,a,b,x))
    return result


def train_selector(data,groups):
    vectors,targets = [],[]
    for (_,row),(keys,_,_,x) in zip(data,groups,strict=True):
        vectors.extend(x)
        targets.extend(int(hit(row,*key)) for key in keys)
    return fit_linear(vectors,targets,penalty=100)
