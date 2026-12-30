"""Refit the CV winner once, calibrate, and compare to v2 on paired dev claims."""
import json
import shutil
from pathlib import Path

import numpy as np
from safetensors.torch import save_file

from engine import LABELS, NLI, calibrate, digest, rows
from experiment import arrays, scores
from fusion import linear
from phase13 import cached
from phase13b import (OUT, design, labels, load_cache, neural_logits, prepare, summary,
                      train_block, train_ranker, weighted_head)
from reasoning import manifest


def evaluate(data, config, block, docs):
    ctx = config["context"]
    design_rows = design(data, config["ranker"], docs, ctx, config["polarity"])
    deep = neural_logits(block, data)[:, :1+int(ctx)].mean(1)
    pred = []
    for (r, row), (x, ranked), nn, y in zip(data, design_rows, deep, labels(data), strict=True):
        logits = linear(config["head"], x) + config["mix"]*nn
        pred.append(dict(id=row["id"], logits=logits.tolist(), target=int(y),
                         ranks=r["ranks"], doc=ranked[0]["doc"], sentence=ranked[0]["sentence"],
                         ms=0))
    return pred


def paired(pred):
    previous = rows("runs/v2/dev.jsonl")
    if [p["id"] for p in previous] != [p["id"] for p in pred]:
        raise ValueError("Misaligned v2 predictions")
    x, y = arrays(pred)
    old, target = arrays(previous)
    np.testing.assert_array_equal(y, target)
    diff = (x.argmax(1)==y).astype(float) - (old.argmax(1)==y)
    def interval(d):
        sample = np.random.default_rng(42).choice(d, size=(10000,len(d))).mean(1)
        return np.quantile(sample, [.025,.975]).tolist()
    return dict(v2=summary(y, old.argmax(1)), v3=summary(y, x.argmax(1)),
                accuracy_ci=interval(diff), recall_ci=interval(diff[y==0]),
                fixed=int(sum(diff>0)), regressed=int(sum(diff<0)))


def main():
    search = json.loads(Path("reports/v3-search.json").read_text())
    context, polarity, weight, mix = search["winner"]
    data, hold, model, docs = prepare()
    ranker = train_ranker(data)
    block = train_block(model, data)
    x = [p[0] for p in design(data, ranker, docs, context, polarity)]
    config = dict(head=weighted_head(x, labels(data), weight), ranker=ranker,
                  context=context, polarity=polarity, mix=mix, weight=weight)
    cal = evaluate(hold, config, block, docs)
    t = calibrate(*arrays(cal))
    dev = rows("data/claims_dev.jsonl")
    examples = cached("dev", dev)
    load_cache("dev", examples, model)
    pred = evaluate(examples, config, block, docs)
    OUT.mkdir(exist_ok=False)
    for name in ["model.safetensors", "tokenizer_config.json", "config.json",
                 "tokenizer.json", "special_tokens_map.json", "vocab.json", "merges.txt"]:
        if (NLI/name).exists():
            shutil.copy2(NLI/name, OUT/name)
    save_file(block.state_dict(), OUT/"domain.safetensors")
    (OUT/"heads.json").write_text(json.dumps(config, allow_nan=False))
    for tag, records in [("dev", pred), ("calibration", cal)]:
        (OUT/f"{tag}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))
    raw, scaled = [scores(pred, dev, temp) for temp in (1, t)]
    for metrics in (raw, scaled):
        metrics.pop("p95_ms")
    result = dict(architecture="context", temperature=t, labels=LABELS, files=manifest(OUT),
                  base=NLI.name, selected=search["winner"], train=digest("data/claims_train.jsonl"),
                  dev=digest("data/claims_dev.jsonl"), raw=raw, scaled=scaled, paired=paired(pred))
    content = json.dumps(result, indent=2, allow_nan=False)+"\n"
    (OUT/"release.json").write_text(content)
    Path("reports/v3.json").write_text(content)
    print(scaled, result["paired"])


if __name__ == "__main__":
    main()
