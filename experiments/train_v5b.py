"""Select using citation-grouped folds, calibrate separately and compare on dev."""
import json
import shutil
from pathlib import Path

import numpy as np
from safetensors.torch import save_file

from cache_v5b import attach
from engine import LABELS, NLI, RANK, calibrate, digest, documents, load, rows, split
from experiment import arrays, scores
from fusion import fit_linear, linear
from hard_block import RankBlock
from mine_v5b import apply_block, counts, mine, tune
from phase13 import partition
from phase13b import folds, labels, summary
from shortlist import key
from train_ensemble import train_ranker
from train_v5 import (check_sources, evaluate, load as records, rank_of, rank_stats,
                      train_head, train_ranking, write)
from v5 import order
from v5b import augment, blend, features, manifest, signals

OUT = Path("runs/v5b")
STRENGTHS = (.05,.1,.25,.5,1.)


def read(tag, data, docs):
    return attach(tag,records(tag,data,docs),docs)


def matrix(data, docs, heads, contrast):
    return np.array([features(r,row["claim"],docs,heads,contrast)[0] for r,row in data])


def fit_rival(pairs):
    delta = np.asarray([np.subtract(signals(a),signals(b)) for _,a,b,_ in pairs])
    return fit_linear(np.vstack([delta,-delta]),[1]*len(delta)+[0]*len(delta),penalty=200)


def search(data,docs,initial):
    ranks, models, mining = {}, [], []
    for i,(train,val) in enumerate(folds(data)):
        heads = train_ranking(train,"expanded",train_ranker(train))
        for hard in (False,True):
            pairs = mine(train,heads,hard)
            block = tune(initial,pairs)
            apply_block(block,val)
            heads["rival"] = fit_rival(pairs)
            grid = [(s,r) for s in STRENGTHS for r in (0.,.25,.5,1.)]
            if hard:
                grid.append((0.,0.))
            for r,row in val:
                if not row["evidence"]:
                    continue
                group = augment(r["expanded"],heads)
                for strength,rival in grid:
                    h = blend(heads,strength,rival)
                    name = "v5" if not strength else ("hard" if hard else "random")
                    result = ranks.setdefault((name,strength,rival),[])
                    result.append(rank_of(row,order(group,h,0.)[0]))
        mining.append(counts(pairs))
        models.append((train,val,heads,block))
        print("Fold",i+1,mining[-1],flush=True)
    table = {k:rank_stats(v) for k,v in ranks.items()}
    _,strength,rival = max((k for k in table if k[0]=="hard"),key=lambda k:(table[k]["hit1"],table[k]["mrr"]))
    print("Reranking",strength,rival,table["hard",strength,rival],flush=True)
    truth, guesses = [], {}
    for train,val,heads,block in models:
        # Shared records must be rescored with this fold's own block.
        apply_block(block,train+val)
        truth.extend(labels(val))
        h = blend(heads,strength,rival)
        x,z = [matrix(part,docs,h,True) for part in (train,val)]
        for contrast in (False,True):
            end = None if contrast else -9
            for weight in (1.,1.2,1.4,1.6,1.8,2.2):
                for penalty in (50,200):
                    model = train_head(x[:,:end],labels(train),weight,penalty)
                    guesses.setdefault((contrast,weight,penalty),[]).extend(linear(model,z[:,:end]).argmax(1))
    trials = {k:summary(np.asarray(truth),np.asarray(g)) for k,g in guesses.items()}
    viable = [k for k,t in trials.items() if t["recall"]>=.70 and t["precision"]>=.60]
    if not viable:
        raise ValueError("No configuration meets contradiction guardrails")
    winner = max(viable,key=lambda k:trials[k]["accuracy"]+trials[k]["macro_f1"]+trials[k]["f1"])
    selected = dict(strength=strength,rival_weight=rival,contrast=winner[0],weight=winner[1],penalty=winner[2])
    write(Path("reports/v5b-validation.json"),dict(selected=selected,mining=mining,
          ranking={str(k):v for k,v in table.items()},classification={str(k):v for k,v in trials.items()}))
    print(selected,trials[winner],flush=True)
    return selected


def predict(data,docs,cfg,block):
    apply_block(block,data)
    results = []
    for (record,row),target in zip(data,labels(data),strict=True):
        x, ranked = features(record,row["claim"],docs,cfg["rankers"],cfg["contrast"])
        doc, sentence = key(ranked[0])
        results.append(dict(id=row["id"],target=int(target),logits=linear(cfg["head"],x).tolist(),
                            ranks=record["ranks"],doc=doc,sentence=sentence,ms=None,
                            evidence_rank=rank_of(row,ranked) if row["evidence"] else None))
    return results


def main():
    if OUT.exists():
        raise FileExistsError("Preserve existing v5b release")
    check_sources()
    docs = documents()
    train, held = split()
    validation, calibration = partition(read("held",held,docs))
    data = read("fit",train,docs)+validation
    initial = RankBlock(load(RANK)[1]).cpu()
    selection = search(data,docs,initial)
    heads = train_ranking(data,"expanded",train_ranker(data))
    pairs = mine(data,heads)
    heads["rival"] = fit_rival(pairs)
    heads = blend(heads,selection["strength"],selection["rival_weight"])
    block = tune(initial,pairs)
    apply_block(block,data)
    x = matrix(data,docs,heads,selection["contrast"])
    head = train_head(x,labels(data),selection["weight"],selection["penalty"])
    cfg = dict(**selection,rankers=heads,head=head)
    cal = predict(calibration,docs,cfg,block)
    temp = calibrate(*arrays(cal))
    dev = rows("data/claims_dev.jsonl")
    test = read("dev",dev,docs)
    pred = predict(test,docs,cfg,block)
    seen = {d for row in train+held for d in row["cited_doc_ids"]}
    paired = evaluate(test,pred,temp,seen,"v5","v5b")
    previous = evaluate(test,pred,temp,seen,"v4","v5b")
    scaled = paired.pop("scaled")
    OUT.mkdir()
    for f in NLI.iterdir():
        if f.suffix in (".safetensors",".json"):
            shutil.copy2(f,OUT/f.name)
    for tag,items in [("calibration",cal),("dev",pred)]:
        (OUT/f"{tag}.jsonl").write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in items))
    save_file(block.state_dict(),OUT/"rank_block.safetensors")
    write(OUT/"heads.json",cfg)
    result = dict(architecture="hard_negative",labels=LABELS,temperature=temp,files=manifest(OUT),
                  train=digest("data/claims_train.jsonl"),dev=digest("data/claims_dev.jsonl"),
                  selected=selection,mining=counts(pairs),base=NLI.name,raw=scores(pred,dev,1.),
                  scaled=scaled,paired=paired,versus_v4={k:previous[k] for k in
                  ("joint","accuracy","evidence","citation_bootstrap","v4")})
    write(OUT/"release.json",result)
    write(Path("reports/v5b.json"),result)
    print(scaled,paired["rank"],paired["v5b"])


if __name__ == "__main__":
    main()
