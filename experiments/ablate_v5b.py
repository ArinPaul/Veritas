"""Post-selection attribution. Hold classifier settings fixed and refit each variant."""
import json
from pathlib import Path


from engine import RANK, documents, load, rows, split
from experiment import arrays
from hard_block import RankBlock
from mine_v5b import apply_block, counts, mine, tune
from phase13 import partition
from phase13b import labels, summary
from train_ensemble import train_ranker
from train_v5 import check_sources, rank_stats, train_head, train_ranking, write
from train_v5b import OUT, fit_rival, matrix, predict, read
from v5b import blend


def main():
    check_sources()
    selection = json.loads((OUT/"release.json").read_text())["selected"]
    docs = documents()
    train, held = split()
    validation, _ = partition(read("held",held,docs))
    data = read("fit",train,docs)+validation
    test = read("dev",rows("data/claims_dev.jsonl"),docs)
    initial = RankBlock(load(RANK)[1]).cpu()
    heads = train_ranking(data,"expanded",train_ranker(data))
    results = {}
    for variant in ("frozen","random","hard"):
        pairs = mine(data,heads,hard=variant=="hard")
        block = initial if variant=="frozen" else tune(initial,pairs)
        heads["rival"] = fit_rival(pairs)
        scale = int(variant!="frozen")
        rankers = blend(heads,selection["strength"]*scale,selection["rival_weight"]*scale)
        apply_block(block,data)
        x = matrix(data,docs,rankers,selection["contrast"])
        head = train_head(x,labels(data),selection["weight"],selection["penalty"])
        preds = predict(test,docs,dict(**selection,rankers=rankers,head=head),block)
        if variant=="hard" and preds != rows(OUT/"dev.jsonl"):
            raise ValueError("Full-model replay differs from the locked release")
        logits,y = arrays(preds)
        results[variant] = dict(mining=counts(pairs) if scale else None,
            rank=rank_stats([p["evidence_rank"] for p in preds if p["evidence_rank"] is not None]),
            classification=summary(y,logits.argmax(1)))
        print(variant,results[variant],flush=True)
    write(Path("reports/v5b-ablation.json"),results)


if __name__ == "__main__":
    main()
