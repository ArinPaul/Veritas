"""Select evidence and classifier on citation-grouped training folds, then evaluate once."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from engine import LABELS, NLI, calibrate, digest, documents, probabilities, rows, split
from experiment import arrays, scores
from fusion import fit_linear, linear
from phase13 import partition
from phase13b import folds, labels, summary
from review import compare, curve, hit
from shortlist import key
from train_ensemble import attach, train_ranker
from v5 import design, manifest, order, prepare

CACHE = Path("runs/v5-cache")
OUT = Path("runs/v5")
MODES = ("original", "expanded")
PAIR_WEIGHTS = (0., .5, 1.5)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def check_sources():
    prior = json.loads(Path("runs/v4/release.json").read_text())
    for path, expected in prior["files"].items():
        if digest(path) != expected:
            raise ValueError(f"Unexpected v4 dependency {path}")
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"):
        if digest(NLI/name) != prior["files"][f"runs/v4/{name}"]:
            raise ValueError(f"Mismatched base checkpoint {name}")
    for filename in ("sources.json", "paper-sources.json"):
        for f, expected in json.loads((CACHE/filename).read_text()).items():
            if digest(f) != expected:
                raise ValueError(f"Stale v5 cache input {f}")


def load(tag, data, docs):
    items = attach(tag, data)
    extras = rows(CACHE/f"{tag}.jsonl")
    papers = rows(CACHE/f"{tag}-paper.jsonl")
    for (record,row), extra, paper in zip(items, extras, papers, strict=True):
        if not row["id"] == paper["id"] == extra["id"]:
            raise ValueError("Claim alignment error")
        record["paper"] = paper["paper"]
        for mode in MODES:
            group = extra[mode]
            if (len(set(map(key,group))) != len(group) or
                    list(map(key,group[:3])) != list(map(key,record["candidates"]))):
                raise ValueError("Candidate alignment error")
            record[mode] = prepare(group, record, row["claim"], docs)
    return items


def train_ranking(data, mode, base):
    x, y, contrasts = [], [], []
    for record, row in data:
        positive, negative = [], []
        for item in record[mode]:
            target = hit(row, *key(item))
            x.append(item["vector"])
            y.append(int(target))
            (positive if target else negative).append(np.asarray(item["vector"]))
        # Only candidates for the same claim compete. NEI contributes point negatives.
        contrasts.extend(a-b for a in positive for b in negative)
    pairs = np.array(contrasts)
    pair = fit_linear(np.concatenate([pairs,-pairs]), [1]*len(pairs)+[0]*len(pairs))
    return dict(base=base, point=fit_linear(x,y), pair=pair)


def rank_stats(rankings):
    ranks = np.asarray(rankings)
    return dict(n=len(ranks), hit1=float(np.mean(ranks==1)),
                hit3=float(np.mean((ranks>0)&(ranks<=3))), hit6=float(np.mean(ranks>0)),
                mrr=float(np.mean((ranks>0)/np.maximum(ranks,1))))


def rank_of(row, ranked):
    return next((i for i,c in enumerate(ranked,1) if hit(row,*key(c))), 0)


def design_set(data, docs, heads, mode, pair_weight, use_paper):
    return [design(record,row["claim"],docs,heads,mode,pair_weight,use_paper)
            for record,row in data]


def train_head(x, y, weight, penalty):
    # Only contradiction examples need extra weight. Scale penalty with replication.
    count = np.where(y == 0, int(round(5*weight)), 5)
    return fit_linear(np.repeat(x,count,axis=0), np.repeat(y,count), penalty=5*penalty)


def search(data, docs):
    fold_models, ranking = [], {}
    for train, val in folds(data):
        base = train_ranker(train)
        models = {}
        for mode in MODES:
            heads = train_ranking(train, mode, base)
            models[mode] = heads
            for alpha in PAIR_WEIGHTS:
                ranks = ranking.setdefault((mode,alpha), [])
                for record, row in val:
                    if row["evidence"]:
                        ranks.append(rank_of(row, order(record[mode],heads,alpha)[0]))
        fold_models.append((train,val,models))
    table = {k:rank_stats(v) for k,v in ranking.items()}
    mode, alpha = max(table, key=lambda k:(table[k]["hit1"], table[k]["mrr"]))
    predictions = {}
    truth = []
    for train, val, models in fold_models:
        truth.extend(labels(val))
        args = (docs, models[mode], mode, alpha, True)
        x, z = [np.asarray([item[0] for item in design_set(part,*args)]) for part in (train,val)]
        for use_paper in (False, True):
            end = None if use_paper else -3
            for weight in (1.,1.4,1.8):
                for penalty in (50,200,600):
                    head = train_head(x[:,:end],labels(train),weight,penalty)
                    output = linear(head,z[:,:end]).argmax(1)
                    predictions.setdefault((use_paper,weight,penalty),[]).extend(output)
    trials = {k:summary(np.array(truth),np.array(v)) for k,v in predictions.items()}
    eligible = [k for k,v in trials.items() if v["recall"]>=.60 and v["precision"]>=.55]
    if not eligible:
        raise ValueError("No classifier meets v4 contradiction guardrails")
    winner = max(eligible,key=lambda k:(trials[k]["accuracy"]+trials[k]["macro_f1"],trials[k]["f1"]))
    return dict(mode=mode, pair_weight=alpha, use_paper=winner[0], weight=winner[1],
                penalty=winner[2]), dict(ranking={str(k):v for k,v in table.items()},
                                        classification={str(k):v for k,v in trials.items()})


def fit(data, docs, selection):
    heads = train_ranking(data,selection["mode"],train_ranker(data))
    args = [selection[k] for k in ("mode","pair_weight","use_paper")]
    x = [v[0] for v in design_set(data,docs,heads,*args)]
    head = train_head(x,labels(data),selection["weight"],selection["penalty"])
    return dict(**selection, rankers=heads, head=head)


def predict(data, docs, cfg):
    design_rows = design_set(data,docs,cfg["rankers"],cfg["mode"],cfg["pair_weight"],cfg["use_paper"])
    pred = []
    for (record,row),(x,ranked),target in zip(data,design_rows,labels(data),strict=True):
        doc, sentence = key(ranked[0])
        pred.append(dict(id=row["id"], target=int(target), logits=linear(cfg["head"],x).tolist(),
                         ranks=record["ranks"], doc=doc, sentence=sentence, ms=None,
                         evidence_rank=rank_of(row,ranked) if row["evidence"] else None))
    return pred


def grouped_interval(data, delta):
    """Resample connected citation groups and retain the claim-weighted estimand."""
    owner = {}
    components = []
    for i, (_,row) in enumerate(data):
        ids = row["cited_doc_ids"]
        joined = {i}
        for paper in ids:
            if paper in owner:
                joined.update(owner[paper])
        for member in joined:
            for paper in data[member][1]["cited_doc_ids"]:
                owner[paper] = joined
    groups = {tuple(sorted(group)) for group in owner.values()}
    for group in sorted(groups):
        components.append((delta[list(group)].sum(),len(group)))
    totals, sizes = np.asarray(components).T
    sample = np.random.default_rng(42).integers(len(groups),size=(10000,len(groups)))
    draws = totals[sample].sum(1)/sizes[sample].sum(1)
    return dict(groups=len(groups),ci95=np.quantile(draws,[.025,.975]).tolist())


def evaluate(data, pred, t, seen, baseline="v4", candidate="v5"):
    prior = rows(f"runs/{baseline}/dev.jsonl")
    if [(p["id"],p["target"]) for p in pred] != [(p["id"],p["target"]) for p in prior]:
        raise ValueError("Mismatched dev claims")
    x,y = arrays(pred)
    current, previous = x.argmax(1), arrays(prior)[0].argmax(1)
    eligible = [i for i,(_,row) in enumerate(data) if row["evidence"]]
    fresh = [i for i,(_,row) in enumerate(data) if seen.isdisjoint(row["cited_doc_ids"])]
    old_hits = np.array([hit(data[i][1],prior[i]["doc"],prior[i]["sentence"]) for i in eligible])
    ranks = [pred[i]["evidence_rank"] for i in eligible]
    new_hits = np.array(ranks)==1
    joint = {baseline:int((old_hits & (previous[eligible]==y[eligible])).sum()),
             candidate:int((new_hits & (current[eligible]==y[eligible])).sum()), "n":len(eligible)}
    delta = (current==y).astype(int) - (previous==y)
    clustered = dict(accuracy=grouped_interval(data,delta),
                     hit1=grouped_interval([data[i] for i in eligible],new_hits.astype(int)-old_hits))
    sweep = curve(probabilities(x,t).max(1),current==y)
    return dict(joint=joint, citation_bootstrap=clustered, review=[sweep[i] for i in (70,75,80,85,90)],
                **{baseline:summary(y,previous),candidate:summary(y,current)}, accuracy=compare(y,current,previous),
                rank=rank_stats(ranks), evidence=compare(np.ones(len(ranks)),np.array(ranks)==1,old_hits),
                unseen={"n":len(fresh),baseline:summary(y[fresh],previous[fresh]),
                        candidate:summary(y[fresh],current[fresh])},
                scaled=scores(pred,[row for _,row in data],t))


def main(search_only):
    if OUT.exists():
        raise FileExistsError("Preserve the existing v5 release")
    check_sources()
    docs = documents()
    train, held = split()
    validation, calibration = partition(load("held",held,docs))
    data = load("fit",train,docs)+validation
    selection, table = search(data, docs)
    write(Path("reports/v5-validation.json"),dict(selected=selection,**table))
    print("Grouped selection",selection,table["ranking"],flush=True)
    if search_only:
        return
    cfg = fit(data,docs,selection)
    cal = predict(calibration,docs,cfg)
    temp = calibrate(*arrays(cal))
    dev = rows("data/claims_dev.jsonl")
    test = load("dev",dev,docs)
    pred = predict(test,docs,cfg)
    # Same-budget retrieval control. Compute only after the winner is locked.
    budgets = {}
    for mode in MODES:
        ranks = [rank_of(row,record[mode]) for record,row in test if row["evidence"]]
        budgets[mode] = dict(hit6=rank_stats(ranks)["hit6"], count=sum(r>0 for r in ranks),
                             n=len(ranks), min_size=min(len(record[mode]) for record,_ in test))
    seen = {doc for row in train+held for doc in row["cited_doc_ids"]}
    stats = evaluate(test,pred,temp,seen)
    OUT.mkdir()
    for f in NLI.iterdir():
        if f.suffix in (".safetensors",".json"):
            shutil.copy2(f,OUT/f.name)
    for tag,records in [("calibration",cal),("dev",pred)]:
        (OUT/f"{tag}.jsonl").write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in records))
    write(OUT/"heads.json",cfg)
    scaled = stats.pop("scaled")
    result = dict(architecture="wide", labels=LABELS, temperature=temp, files=manifest(OUT),
                  train=digest("data/claims_train.jsonl"),dev=digest("data/claims_dev.jsonl"),
                  candidate_budgets=budgets,selected=selection,base=NLI.name,raw=scores(pred,dev,1.),scaled=scaled,paired=stats)
    write(OUT/"release.json",result)
    write(Path("reports/v5.json"),result)
    print(scaled,stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--search-only",action="store_true")
    main(parser.parse_args().search_only)
