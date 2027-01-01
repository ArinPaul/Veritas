"""Grouped selection, calibration and final evaluation for the DeBERTa comparison."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from engine import LABELS, NLI, calibrate, digest, documents, rows, split
from ensemble import design_one, evidence_vector, manifest
from experiment import arrays, scores
from fusion import fit_linear, linear
from phase13 import cached, partition
from phase13b import folds, labels, summary, weighted_head
from release13b import paired

OUT = Path("runs/v4-oof")
WEIGHTS = [1., 1.2, 1.4, 1.6, 1.8, 2.0]


def attach(name, data):
    result = cached(name, data)
    extra = rows(f"runs/{name}-strong.jsonl")
    for (record, row), item in zip(result, extra, strict=True):
        if item["id"] != row["id"] or np.shape(item["scores"]) != (4, 3):
            raise ValueError("Invalid score cache")
        record["scores"] = item["scores"]
    return result


def train_ranker(data):
    x, y = [], []
    for r, row in data:
        for c, s in zip(r["candidates"], r["scores"][:3], strict=True):
            groups = row["evidence"].get(c["doc"], [])
            y.append(int(any(c["sentence"] in g["sentences"] for g in groups)))
            x.append(evidence_vector(c, s))
    return fit_linear(x, y)


def design(data, ranker, docs, context, polarity):
    return [design_one(ranker, r, row["claim"], docs, context, polarity) for r, row in data]


def cross_fit(data):
    """Fit only inside the current training partition, never across outer folds."""
    plans = []
    for fit, held in folds(data):
        if not fit or not held:
            raise ValueError("Need at least four independent citation groups")
        plans.append((train_ranker(fit), held))
    return plans


def head_inputs(data, plans, docs, context, polarity):
    by_id = {}
    for ranker, held in plans:
        for (_, row), (vector, _) in zip(held, design(held, ranker, docs, context, polarity), strict=True):
            if row["id"] in by_id:
                raise ValueError("Repeated training claim")
            by_id[row["id"]] = vector
    return [by_id[row["id"]] for _, row in data]


def select(table):
    eligible = [k for k,r in table.items() if r["recall"] >= .60 and r["precision"] >= .55]
    if not eligible:
        raise ValueError("No model meets validation recall and precision requirements")
    return max(eligible, key=lambda k: (table[k]["accuracy"] + .5*table[k]["f1"],
                                         table[k]["macro_f1"]))


def search(data, docs, name=OUT.name, *, legacy=False):
    results = {}
    truth = []
    for train, val in folds(data):
        truth.extend(labels(val))
        ranker = train_ranker(train)
        plans = [(ranker, train)] if legacy else cross_fit(train)
        for context in [False, True]:
            for polarity in [False, True]:
                args = (ranker, docs, context, polarity)
                x = head_inputs(train, plans, docs, context, polarity)
                z = [p[0] for p in design(val, *args)]
                for weight in WEIGHTS:
                    raw = linear(weighted_head(x, labels(train), weight), z)
                    results.setdefault((context, polarity, weight), []).extend(raw.argmax(1))
    table = {k:summary(np.array(truth), np.array(v)) for k, v in results.items()}
    for k,r in table.items():
        print(k, *(round(r[m],4) for m in ("accuracy","precision","recall","f1")))
    winner = select(table)
    print("Selected", winner)
    Path(f"reports/{name}-search.json").write_text(json.dumps(dict(
        winner=winner, cv={str(k):v for k,v in table.items()}), indent=2)+"\n")
    return winner


def evaluate(data, config, docs):
    designs = design(data, config["ranker"], docs, config["context"], config["polarity"])
    result = []
    for (record, row), (x, ranked), y in zip(data, designs, labels(data), strict=True):
        result.append(dict(id=row["id"], target=int(y), doc=ranked[0]["doc"],
                           sentence=ranked[0]["sentence"], ranks=record["ranks"],
                           logits=linear(config["head"], x).tolist(), ms=None))
    return result


def main(*, legacy=False):
    out = Path("runs/v4") if legacy else OUT
    if out.exists():
        raise FileExistsError(out)
    sources = json.loads(Path("runs/strong-sources.json").read_text())
    if any(digest(p) != value for p, value in sources.items()):
        raise ValueError("Regenerate DeBERTa scores")
    train, held = split()
    val, hold = partition(attach("held", held))
    fit = attach("fit", train) + val
    docs = documents()
    context, polarity, weight = search(fit, docs, out.name, legacy=legacy)
    ranker = train_ranker(fit)
    plans = [(ranker, fit)] if legacy else cross_fit(fit)
    x = head_inputs(fit, plans, docs, context, polarity)
    config = dict(context=context, polarity=polarity, weight=weight, ranker=ranker,
                  head=weighted_head(x, labels(fit), weight))
    cal = evaluate(hold, config, docs)
    t = calibrate(*arrays(cal))
    dev = rows("data/claims_dev.jsonl")
    pred = evaluate(attach("dev", dev), config, docs)
    out.mkdir(exist_ok=False)
    for file in NLI.iterdir():
        if file.is_file() and file.suffix in [".json", ".safetensors"]:
            shutil.copy2(file, out/file.name)
    for tag, records in [("dev", pred), ("calibration", cal)]:
        (out/f"{tag}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))
    (out/"heads.json").write_text(json.dumps(config, allow_nan=False))
    report = dict(architecture="ensemble", labels=LABELS, temperature=t, files=manifest(out),
                  base=NLI.name, train=digest("data/claims_train.jsonl"), dev=digest("data/claims_dev.jsonl"),
                  raw=scores(pred, dev, 1), scaled=scores(pred, dev, t),
                  selected=[context, polarity, weight])
    if legacy:
        stats = paired(pred)
        stats[out.name] = stats.pop("v3")
        report["paired"] = stats
    else:
        report["stacking"] = "4 inner citation-group folds per outer training set and final fit"
    content = json.dumps(report, indent=2, allow_nan=False)+"\n"
    (out/"release.json").write_text(content)
    Path(f"reports/{out.name}.json").write_text(content)
    print(report["scaled"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy", action="store_true", help="Reproduce the original v4 release")
    main(legacy=parser.parse_args().legacy)
