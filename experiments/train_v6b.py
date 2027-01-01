"""Grouped selection, calibration and frozen-vs-adapted evaluation for Veritas v6B."""
import json
import shutil
from pathlib import Path

import numpy as np
from safetensors.torch import save_file

from adapt_v6b import adapt, groups, logits, states, train_selector
from cache_v6b import ROOT, check
from engine import LABELS, NLI, calibrate, digest, documents, rows, split
from experiment import arrays, scores
from fusion import linear
from phase13 import partition
from phase13b import folds, labels, summary
from review import hit
from science_nli import ScientificNLI
from strong import verifier
from train_v5 import evaluate, rank_stats, train_head, write
from train_v6 import matrix, read, select
from v6 import manifest as parent_manifest, split_head
from v6b import manifest, rerank, signal

BASE = Path("runs/v6")
OUT = Path("runs/v6b")
PRIORS = (0.,.25,.5,1.,2.)


def rank(row,keys):
    return next((i for i,key in enumerate(keys,1) if hit(row,*key)),0)


def design(data,items,selector,prior,mode):
    base = matrix(data,"overview",True)
    extra, ranked = [],[]
    for keys,a,b,x in items:
        order,scores = rerank(selector,x,prior)
        extra.append(signal(b,a,order,scores,mode))
        ranked.append([keys[j] for j in order])
    return np.column_stack((base,extra)),ranked


def search(data,docs,initial,cache,raw):
    ranking = {p:[] for p in PRIORS}
    parts = []
    for i,(fit,val) in enumerate(folds(data)):
        train,held = read(f"train{i}",fit),read(f"val{i}",val)
        model,counts = adapt(initial,train,cache,raw)
        tuned = logits(model,cache)
        a,b = [groups(part,docs,raw,tuned) for part in (train,held)]
        selector = train_selector(train,a)
        for (_,row),(keys,_,_,x) in zip(held,b,strict=True):
            if row["evidence"]:
                for p in PRIORS:
                    order,_ = rerank(selector,x,p)
                    ranking[p].append(rank(row,[keys[j] for j in order]))
        parts.append((train,held,a,b,selector))
        print("Fold",i+1,counts,flush=True)
    ranks = {k:rank_stats(r) for k,r in ranking.items()}
    prior = max(PRIORS,key=lambda p:(ranks[p]["hit1"],ranks[p]["mrr"]))
    print("Rank",ranks,flush=True)
    truth,guesses,control = [],{},[]
    for train,held,a,b,selector in parts:
        y = labels(train)
        truth.extend(labels(held))
        h = train_head(matrix(train,"overview",True),y,1.8,200)
        control.extend(linear(h,matrix(held,"overview",True)).argmax(1))
        for mode in ("pooled","agreement"):
            x,z = [design(part,g,selector,prior,mode)[0] for part,g in ((train,a),(held,b))]
            for weight in (1.,1.2,1.4,1.6,1.8):
                for penalty in (50,100,200):
                    h = train_head(x,y,weight,penalty)
                    guesses.setdefault((mode,weight,penalty),[]).extend(linear(h,z).argmax(1))
    trials = {k:summary(np.array(truth),np.array(v)) for k,v in guesses.items()}
    baseline = summary(np.array(truth),np.array(control))
    eligible = [k for k,v in trials.items() if v["precision"]>=.70 and v["recall"]>=.68]
    if not eligible:
        raise ValueError("No setting satisfies grouped contradiction criteria")
    def objective(k):
        t = trials[k]
        return t["accuracy"]+t["macro_f1"]+t["f1"]+.25*t["precision"],t["accuracy"]
    winner = max(eligible,key=objective)
    cfg = dict(prior=prior,signal=winner[0],weight=winner[1],penalty=winner[2])
    write(Path("reports/v6b-validation.json"),dict(selected=cfg,baseline=baseline,
          winner=trials[winner],ranking=ranks,trials=[dict(signal=m,weight=w,penalty=p,**v)
          for (m,w,p),v in trials.items()]))
    print("Choice",cfg,trials[winner],flush=True)
    return cfg


def predict(data,items,selector,head,cfg):
    x,ranked = design(data,items,selector,cfg["prior"],cfg["signal"])
    pred = []
    for (item,row),keys,z,y in zip(data,ranked,linear(head,x),labels(data),strict=True):
        doc,i = keys[0]
        pred.append(dict(id=row["id"],target=int(y),logits=z.tolist(),ms=None,doc=doc,sentence=i,
                         evidence_rank=rank(row,keys) if row["evidence"] else None,
                         ranks=item["ranks"],passages=[dict(doc_id=v["doc_id"],sentence_ids=v["sentence_ids"])
                         for v in select(item,"overview")]))
    return pred


def compare_models(test,pred):
    z,y = arrays(pred)
    new = z.argmax(1)
    old = arrays(rows(BASE/"dev.jsonl"))[0].argmax(1)
    # Resample entire connected citation components for a paired precision interval.
    by_doc = {}
    for i,(_,row) in enumerate(test):
        docs = row["cited_doc_ids"]
        members = {i}.union(*(by_doc.get(d,set()) for d in docs))
        for j in members:
            for d in test[j][1]["cited_doc_ids"]:
                by_doc[d] = members
    components = sorted({tuple(sorted(v)) for v in by_doc.values()})
    sample = np.random.default_rng(42).integers(len(components),size=(10000,len(components)))
    def precision(output):
        counts = np.stack([(output==0)&(y==0),output==0],axis=1)
        totals = np.array([counts[list(g)].sum(0) for g in components])
        tp,called = totals[sample].sum(1).T
        return tp/np.maximum(called,1)
    return dict(precision_delta_ci95=np.quantile(precision(new)-precision(old),[.025,.975]).tolist(),
                false_positives_removed=int(((old==0)&(new!=0)&(y!=0)).sum()),
                false_positives_added=int(((old!=0)&(new==0)&(y!=0)).sum()),
                recovered=int(((old!=0)&(new==0)&(y==0)).sum()),
                lost=int(((old==0)&(new!=0)&(y==0)).sum()))


def main():
    if OUT.exists():
        raise FileExistsError("Preserve the existing v6B release")
    check()
    for path,expected in json.loads((ROOT/"sources.json").read_text()).items():
        if digest(path)!=expected:
            raise ValueError(f"Stale v6B state cache {path}")
    if parent_manifest(BASE)!=json.loads((BASE/"release.json").read_text())["files"]:
        raise ValueError("Unexpected v6 artifacts")
    old = json.loads((BASE/"heads.json").read_text())
    if old["mode"]!="overview" or not old["interactions"]:
        raise ValueError("Expected the v6 two-passage configuration")
    docs = documents()
    train,held = split()
    valid,cal = partition([(None,r) for r in held])
    data = read("fit",[(None,r) for r in train]+valid)
    initial = ScientificNLI(verifier()[1]).cpu().eval()
    cache = states("fit")
    raw = logits(initial,cache)
    cfg = search(data,docs,initial,cache,raw)
    block,counts = adapt(initial,data,cache,raw)
    def fit(model):
        items = groups(data,docs,raw,logits(model,cache))
        selector = train_selector(data,items)
        x,_ = design(data,items,selector,cfg["prior"],cfg["signal"])
        head = train_head(x,labels(data),cfg["weight"],cfg["penalty"])
        return selector,head
    selector,head = fit(block)
    frozen_selector,frozen_head = fit(initial)
    calibration = read("cal",cal)
    states_cal = states("cal")
    items = groups(calibration,docs,logits(initial,states_cal),logits(block,states_cal))
    calibrated = predict(calibration,items,selector,head,cfg)
    temp = calibrate(*arrays(calibrated))
    dev = rows("data/claims_dev.jsonl")
    test = read("dev",[(None,r) for r in dev])
    states_dev = states("dev")
    frozen = logits(initial,states_dev)
    items = groups(test,docs,frozen,logits(block,states_dev))
    pred = predict(test,items,selector,head,cfg)
    ablation = predict(test,groups(test,docs,frozen,frozen),frozen_selector,frozen_head,cfg)
    seen = {d for row in train+held for d in row["cited_doc_ids"]}
    paired = evaluate(test,pred,temp,seen,"v6","v6b")
    champ = evaluate(test,pred,temp,seen,"v4","v6b")
    scaled = paired.pop("scaled")
    def metrics(records):
        x,y = arrays(records)
        return dict(classification=summary(y,x.argmax(1)),
                    ranking=rank_stats([p["evidence_rank"] for p in records if p["evidence_rank"] is not None]))
    write(Path("reports/v6b-ablation.json"),dict(frozen=metrics(ablation),adapted=metrics(pred)))
    base,extra = split_head(head,len(old["head"]["center"])+len(old["passage_head"]["center"]))
    first,passage = split_head(base,len(old["head"]["center"]))
    OUT.mkdir()
    for name in ("config.json","tokenizer_config.json","tokenizer.json","model.safetensors",
                 "rank_block.safetensors"):
        shutil.copy2(BASE/name,OUT/name)
    for tag,records in [("calibration",calibrated),("dev",pred)]:
        (OUT/f"{tag}.jsonl").write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in records))
    save_file(block.state_dict(),OUT/"science.safetensors")
    write(OUT/"heads.json",{**old,**cfg,"head":first,"passage_head":passage,
                           "science_head":extra,"science_rank":selector})
    result = dict(architecture="scientific_nli",labels=LABELS,temperature=temp,files=manifest(OUT),
                  train=digest("data/claims_train.jsonl"),dev=digest("data/claims_dev.jsonl"),
                  selected=cfg,base=NLI.name,raw=scores(pred,dev,1.),scaled=scaled,paired=paired,
                  training_examples=counts,contradictions=compare_models(test,pred),
                  versus_v4={k:champ[k] for k in ("joint","accuracy","citation_bootstrap","v4")})
    write(OUT/"release.json",result)
    write(Path("reports/v6b.json"),result)
    print(scaled,paired["v6b"],paired["rank"])


if __name__=="__main__":
    main()
