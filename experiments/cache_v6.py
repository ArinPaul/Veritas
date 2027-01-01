"""Build fold-specific evidence and reuse identical frozen DeBERTa passages."""
import json
from pathlib import Path

from safetensors.torch import load_file

from cache_v5 import batches, save
from engine import BM25, RANK, digest, documents, load, rows, split
from hard_block import RankBlock
from mine_v5b import apply_block, mine, tune
from passages import paper, passages
from phase13 import partition
from phase13b import folds
from shortlist import key
from strong import score, verifier
from train_ensemble import train_ranker
from train_v5 import check_sources, train_ranking, write
from train_v5b import fit_rival, read
from v5b import blend, features, manifest

ROOT = Path("runs/v6-cache")
BASE = Path("runs/v5b")


def build_rows(data, docs, lexical, heads, block, requests):
    apply_block(block,data)
    output = []
    for record,row in data:
        claim = row["claim"]
        x, ranked = features(record,claim,docs,heads,True)
        keys = list(map(key,ranked))
        views = passages(docs,keys)
        for view in views:
            ident = (claim,view["text"])
            requests.setdefault(ident,[]).append(view)
        top = paper(docs,lexical,record["ranks"],claim)
        top["scores"] = record["paper"]
        output.append(dict(id=row["id"],x=x,ranked=keys,views=views,paper=top,
                           ranks=record["ranks"],anchor=ranked[0]["nli"],context=record["scores"][3]))
    return output


def main():
    ROOT.mkdir(exist_ok=True)
    check_sources()
    if manifest(BASE) != json.loads((BASE/"release.json").read_text())["files"]:
        raise ValueError("v5B release has changed")
    cfg = json.loads((BASE/"heads.json").read_text())
    docs = documents()
    lexical = BM25(docs)
    train,held = split()
    valid,cal = partition(read("held",held,docs))
    data = read("fit",train,docs)+valid
    initial = RankBlock(load(RANK)[1]).cpu()
    requests, tables = {}, {}
    for i,(fit,val) in enumerate(folds(data)):
        print("Refitting v5B ranker",i+1,flush=True)
        heads = train_ranking(fit,"expanded",train_ranker(fit))
        pairs = mine(fit,heads)
        heads["rival"] = fit_rival(pairs)
        heads = blend(heads,cfg["strength"],cfg["rival_weight"])
        block = tune(initial,pairs)
        for tag,part in (("train",fit),("val",val)):
            tables[f"{tag}{i}"] = build_rows(part,docs,lexical,heads,block,requests)
    initial.load_state_dict(load_file(BASE/"rank_block.safetensors"))
    initial.eval()
    for tag,part in (("fit",data),("cal",cal),("dev",read("dev",rows("data/claims_dev.jsonl"),docs))):
        tables[tag] = build_rows(part,docs,lexical,cfg["rankers"],initial,requests)
    model = verifier()
    work = [(views, text, claim) for (claim,text),views in requests.items()]
    print("Unique passages",len(work),flush=True)
    for i,batch in enumerate(batches(work,12)):
        groups,texts,claims = zip(*batch)
        values = score(model,list(texts),list(claims))
        for group,logits in zip(groups,values,strict=True):
            for view in group:
                view["scores"] = logits
        if i%15 == 0:
            print("Scored",min(len(work),(i+1)*12),flush=True)
    files = ["passages.py","experiments/cache_v6.py","experiments/train_v5b.py",
             "experiments/mine_v5b.py","experiments/phase13b.py",BASE/"release.json",
             "data/claims_train.jsonl","data/claims_dev.jsonl"]
    for tag,items in tables.items():
        path = ROOT/f"{tag}.jsonl"
        save(path,items)
        files.append(path)
    write(ROOT/"sources.json",{str(f):digest(f) for f in files})


if __name__ == "__main__":
    main()
