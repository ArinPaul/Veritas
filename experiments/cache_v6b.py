"""Cache frozen attention states for sentence candidates and training rationales."""
import json
from pathlib import Path

import torch
from engine import digest, documents, rows
from science_nli import ScientificNLI, candidates, encode
from strong import STRONG, verifier
from train_v5 import write
from cache_v6 import ROOT as INPUT

ROOT = Path("runs/v6b-cache")


def check():
    for path,value in json.loads((INPUT/"sources.json").read_text()).items():
        if digest(path)!=value:
            raise ValueError(f"Stale v6 input {path}")


def main():
    check()
    ROOT.mkdir(exist_ok=True)
    docs = documents()
    model = verifier()
    block = ScientificNLI(model[1]).eval()
    paths = [INPUT/"sources.json","science_nli.py","experiments/cache_v6b.py",
             STRONG/"model.safetensors",STRONG/"tokenizer.json",STRONG/"config.json"]
    for tag in ("fit","cal","dev"):
        dataset = "dev" if tag=="dev" else "train"
        data = {r["id"]:r for r in rows(f"data/claims_{dataset}.jsonl")}
        work = {}
        for record in rows(INPUT/f"{tag}.jsonl"):
            row = data[record["id"]]
            groups = [(d,(i,)) for d,i in candidates(record["ranked"],record["paper"])]
            if tag=="fit":
                groups.extend((doc,tuple(sorted(g["sentences"])))
                              for doc,gs in row["evidence"].items() for g in gs)
            for doc,ids in groups:
                text = " ".join(docs[doc]["abstract"][i] for i in ids)
                work[row["id"],doc,ids] = (text,row["claim"])
        keys = sorted(work,key=lambda k: sum(map(len,work[k])))
        print(tag,len(keys),flush=True)
        states = []
        for start in range(0,len(keys),20):
            chunk = keys[start:start+20]
            texts,claims = zip(*(work[k] for k in chunk))
            hidden,logits = encode(model,list(texts),list(claims))
            torch.testing.assert_close(block(hidden),logits,atol=5e-5,rtol=1e-5)
            states.append(hidden.cpu())
            if start%400==0:
                print(tag,start,flush=True)
        target = ROOT/f"{tag}.pt"
        torch.save(dict(keys=keys,states=torch.cat(states)),target)
        paths.append(target)
    write(ROOT/"sources.json",{str(p):digest(p) for p in paths})


if __name__=="__main__":
    main()
