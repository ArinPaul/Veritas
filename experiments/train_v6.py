"""Citation-grouped passage selection, matched controls and calibrated v6 release."""
import json
import shutil
from pathlib import Path

import numpy as np

from cache_v6 import BASE, ROOT
from engine import LABELS, NLI, calibrate, digest, rows, split
from experiment import arrays, scores
from fusion import linear
from phase13 import partition
from phase13b import folds, labels, summary
from review import hit
from train_v5 import evaluate, grouped_interval, train_head, write
from v6 import choose, context_vector, manifest, split_head

OUT = Path("runs/v6")
MODES = ("anchor","papers","overview")
WEIGHTS = (1.,1.2,1.4,1.6,1.8)
PENALTIES = (50,200)


def read(tag, data):
    items = rows(ROOT/f"{tag}.jsonl")
    if [item["id"] for item in items] != [row["id"] for _,row in data]:
        raise ValueError(f"Unexpected claim order in {tag}")
    return [(item,row) for item,(_,row) in zip(items,data,strict=True)]


def select(item,mode):
    return choose(item["views"],item["paper"],mode)


def matrix(data,mode,interactions):
    if mode=="control":
        return np.array([item["x"] for item,_ in data])
    return np.array([item["x"]+context_vector(row["claim"],select(item,mode),mode,interactions)
                     for item,row in data])


def search(data):
    guesses,truth = {},[]
    for i,(fit,val) in enumerate(folds(data)):
        train = read(f"train{i}",fit)
        held = read(f"val{i}",val)
        y = labels(train)
        truth.extend(labels(held))
        for mode in ("control",*MODES):
            for interaction in ((False,) if mode=="control" else (False,True)):
                x,z = [matrix(part,mode,interaction) for part in (train,held)]
                for weight in WEIGHTS:
                    for penalty in PENALTIES:
                        head = train_head(x,y,weight,penalty)
                        key = (mode,interaction,weight,penalty)
                        guesses.setdefault(key,[]).extend(linear(head,z).argmax(1))
        print("Completed fold",i+1,flush=True)
    trials = {k:summary(np.array(truth),np.array(pred)) for k,pred in guesses.items()}
    baseline = trials["control",False,1.4,50]
    eligible = [k for k,v in trials.items() if k[0]!="control" and
                v["recall"]>=baseline["recall"] and v["precision"]>=.65]
    if not eligible:
        raise ValueError("No passage model passed the contradiction criteria")
    def objective(k):
        t = trials[k]
        return t["accuracy"]+t["macro_f1"]+t["f1"],t["accuracy"]
    winner = max(eligible,key=objective)
    cfg = dict(zip(("mode","interactions","weight","penalty"),winner,strict=True))
    print("Baseline",baseline,"Selected",cfg,trials[winner],flush=True)
    write(Path("reports/v6-validation.json"),dict(selected=cfg,baseline=baseline,
          winner=trials[winner],trials=[dict(mode=m,interactions=i,weight=w,penalty=p,**v)
                                       for (m,i,w,p),v in trials.items()]))
    return cfg


def predict(data,head,cfg):
    x = matrix(data,cfg["mode"],cfg["interactions"])
    result = []
    for (item,row),logits,target in zip(data,linear(head,x),labels(data),strict=True):
        d,s = item["ranked"][0]
        rank = next((j for j,(doc,index) in enumerate(item["ranked"],1)
                     if hit(row,doc,index)),0) if row["evidence"] else None
        result.append(dict(id=row["id"],target=int(target),logits=logits.tolist(),ms=None,
                           ranks=item["ranks"],doc=d,sentence=s,evidence_rank=rank,
                           passages=[dict(doc_id=v["doc_id"],sentence_ids=v["sentence_ids"])
                                     for v in select(item,cfg["mode"])]))
    return result


def complete(views,row):
    # Require a complete rationale within one premise. Do not union separate papers.
    return any(set(g["sentences"]).issubset(v["sentence_ids"])
               for v in views for g in row["evidence"].get(v["doc_id"],[]))


def diagnostics(test,pred,control):
    logits,y = arrays(pred)
    previous = arrays(rows(BASE/"dev.jsonl"))[0].argmax(1)
    current = logits.argmax(1)
    result = {"matched_control":summary(y,control),"groups":{}}
    for name in ("all_evidence","multi_required","contradiction"):
        ids = []
        for i,(_,r) in enumerate(test):
            lengths = [len(g["sentences"]) for groups in r["evidence"].values() for g in groups]
            if not lengths or (name=="multi_required" and min(lengths)<2):
                continue
            if name=="contradiction" and y[i]!=0:
                continue
            ids.append(i)
        covered = np.array([complete(pred[i]["passages"],test[i][1]) for i in ids])
        correct = current[ids]==y[ids]
        before = previous[ids]==y[ids]
        result["groups"][name] = dict(n=len(ids),complete=int(covered.sum()),
            complete_and_correct=int((covered&correct).sum()),v5b_correct=int(before.sum()),
            v6_correct=int(correct.sum()),fixed=int((correct&~before).sum()),lost=int((before&~correct).sum()))
        if name=="contradiction":
            result["recall_change"] = grouped_interval([test[i] for i in ids],correct.astype(int)-before)
    return result


def main():
    if OUT.exists():
        raise FileExistsError("Preserve existing v6 release")
    for name,expected in json.loads((ROOT/"sources.json").read_text()).items():
        if digest(name)!=expected:
            raise ValueError(f"Stale passage cache for {name}")
    train,held = split()
    valid,cal = partition([(None,r) for r in held])
    data = read("fit",[(None,r) for r in train]+valid)
    cfg = search(data)
    x = matrix(data,cfg["mode"],cfg["interactions"])
    y = labels(data)
    head = train_head(x,y,cfg["weight"],cfg["penalty"])
    control = train_head(matrix(data,"control",False),y,cfg["weight"],cfg["penalty"])
    calibration = predict(read("cal",cal),head,cfg)
    temp = calibrate(*arrays(calibration))
    dev = rows("data/claims_dev.jsonl")
    test = read("dev",[(None,r) for r in dev])
    pred = predict(test,head,cfg)
    old = json.loads((BASE/"heads.json").read_text())
    z = matrix(test,"control",False)
    np.testing.assert_allclose(linear(old["head"],z),arrays(rows(BASE/"dev.jsonl"))[0],atol=1e-6)
    analysis = diagnostics(test,pred,linear(control,z).argmax(1))
    seen = {d for row in train+held for d in row["cited_doc_ids"]}
    paired = evaluate(test,pred,temp,seen,"v5b","v6")
    champ = evaluate(test,pred,temp,seen,"v4","v6")
    scaled = paired.pop("scaled")
    base,additional = split_head(head,z.shape[1])
    OUT.mkdir()
    for name in ("config.json","tokenizer_config.json","tokenizer.json","model.safetensors",
                 "rank_block.safetensors"):
        shutil.copy2(BASE/name,OUT/name)
    for tag,items in [("calibration",calibration),("dev",pred)]:
        (OUT/f"{tag}.jsonl").write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in items))
    write(OUT/"heads.json",{**old,**cfg,"head":base,"passage_head":additional})
    result = dict(architecture="passage",labels=LABELS,temperature=temp,files=manifest(OUT),
                  train=digest("data/claims_train.jsonl"),dev=digest("data/claims_dev.jsonl"),
                  selected=cfg,base=NLI.name,raw=scores(pred,dev,1.),scaled=scaled,paired=paired,
                  analysis=analysis,versus_v4={k:champ[k] for k in
                  ("joint","accuracy","citation_bootstrap","v4")})
    write(OUT/"release.json",result)
    write(Path("reports/v6.json"),result)
    print(scaled,paired["v6"],analysis)


if __name__ == "__main__":
    main()
