"""Within-claim contrastive examples, mined only from the current training fold."""
import copy
import random

import torch
from torch.nn import functional as F

from engine import gold
from review import hit
from shortlist import key
from v5 import order


def mine(data, heads, hard=True, seed=42):
    rng = random.Random(seed)
    pairs = []
    for record, row in data:
        if not row["evidence"]:
            continue
        ranked, _ = order(record["expanded"], heads, 0.)
        negatives = [c for c in ranked if not hit(row,*key(c))]
        if not negatives:
            continue
        for pos in ranked:
            if not hit(row,*key(pos)):
                continue
            # Prefer the most competitive same-paper distractor and the strongest remaining rival.
            same = [c for c in negatives if c["doc"] == pos["doc"]]
            if hard:
                first = (same or negatives)[0]
                choices = [first]+[c for c in negatives if c is not first][:1]
            else:
                choices = rng.sample(negatives,min(2,len(negatives)))
            for neg in choices:
                pairs.append((row["id"],pos,neg,gold(row)=="CONTRADICT"))
    return pairs


def counts(pairs):
    return dict(claims=len({p[0] for p in pairs}), pairs=len(pairs),
                same_paper=sum(a["doc"]==b["doc"] for _,a,b,_ in pairs),
                contradiction=sum(p[3] for p in pairs))


def tune(initial, pairs, epochs=3):
    if not pairs:
        raise ValueError("No annotated contrast pairs")
    torch.manual_seed(42)
    model = copy.deepcopy(initial).train()
    x = torch.stack([c["state"] for _,a,b,_ in pairs for c in (a,b)]).reshape(len(pairs),2,-1)
    weights = torch.tensor([1.5 if contra else 1. for *_,contra in pairs])
    opt = torch.optim.AdamW(model.parameters(),lr=5e-5)
    for _ in range(epochs):
        for idx in torch.randperm(len(pairs)).split(32):
            logits = model(x[idx].flatten(0,1)).view(-1,2)
            loss = (weights[idx]*F.softplus(logits[:,1]-logits[:,0])).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
    return model.eval()


@torch.no_grad()
def apply_block(model, data):
    items = [c for r,_ in data for c in r["expanded"]]
    states = torch.stack([c["state"] for c in items])
    scores = torch.cat([model(x) for x in states.split(256)]).tolist()
    for item, value in zip(items,scores,strict=True):
        item["adapted"] = value
