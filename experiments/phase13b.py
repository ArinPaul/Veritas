"""Paper-grouped experiments and model release for phase 13B."""
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from layout import expected_files
from engine import DEVICE, LABELS, NLI, calibrate, digest, documents, gold, nli, rows, split
from experiment import arrays, scores
from fusion import fit_linear, linear, sentence_features
from phase13 import cached, partition
from reasoning import DomainBlock, attention, features, manifest

ROOT = Path("runs/context")
OUT = Path("runs/v3")


def folds(data, k=4):
    """Assign entire connected components of shared citations to one fold."""
    parent = {}
    def find(p):
        parent.setdefault(p, p)
        while parent[p] != p:
            parent[p] = parent[parent[p]]
            p = parent[p]
        return p
    for _, row in data:
        ids = row["cited_doc_ids"]
        for p in ids:
            parent[find(p)] = find(ids[0])
    groups = {}
    for pair in data:
        groups.setdefault(find(pair[1]["cited_doc_ids"][0]), []).append(pair)
    parts = [[] for _ in range(k)]
    for group in sorted(groups.values(), key=len, reverse=True):
        min(parts, key=len).extend(group)
    for i in range(k):
        yield [p for j, part in enumerate(parts) if j != i for p in part], parts[i]


def labels(data):
    return np.array([LABELS.index(gold(row)) for _, row in data])


def summary(y, pred):
    cm = np.zeros((3, 3), dtype=int)
    np.add.at(cm, (y, pred), 1)
    f1 = 2*cm.diagonal()/np.maximum(1, cm.sum(0)+cm.sum(1))
    return dict(accuracy=float(np.mean(pred == y)), macro_f1=float(f1.mean()),
                recall=float(cm[0, 0]/max(1, cm[0].sum())),
                precision=float(cm[0, 0]/max(1, cm[:, 0].sum())),
                f1=float(f1[0]), confusion=cm.tolist())


@torch.no_grad()
def load_cache(tag, data, model):
    items = torch.load(ROOT/f"{tag}.pt", weights_only=True)
    if [r[0] for r in items] != [r["id"] for _, r in data]:
        raise ValueError("Context alignment error")
    for start in range(0, len(items), 16):
        chunk = items[start:start+16]
        vectors = [v for _, states, _ in chunk for v in states]
        hidden = torch.nn.utils.rnn.pad_sequence(vectors, batch_first=True).float().to(DEVICE)
        mask = torch.arange(hidden.size(1))[None, :] < torch.tensor([len(v) for v in vectors])[:, None]
        states = attention(model, hidden, mask.to(DEVICE))
        for j, (_, _, base) in enumerate(chunk):
            record = data[start+j][0]
            record["states"] = states[2*j:2*j+2].clone()
            record["window"] = base[1]


def train_block(model, data):
    torch.manual_seed(42)
    block = DomainBlock(model).to(DEVICE).train()
    optimizer = torch.optim.AdamW(block.parameters(), lr=3e-5)
    inputs = torch.cat([r["states"] for r, _ in data])
    y = torch.tensor(labels(data), device=DEVICE).repeat_interleave(2)
    for _ in range(3):
        for idx in torch.randperm(len(y), device=DEVICE).split(48):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(block(inputs[idx]), y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(block.parameters(), 1.)
            optimizer.step()
    return block.eval()


def weighted_head(x, y, weight):
    # Integer replication gives exact relative cross-entropy weights.
    copies = np.where(y == 0, int(round(10*weight)), 10)
    return fit_linear(np.repeat(x, copies, axis=0), np.repeat(y, copies), penalty=500)


def train_ranker(data):
    x, y = [], []
    for r, row in data:
        for c in r["candidates"]:
            groups = row["evidence"].get(c["doc"], [])
            y.append(int(any(c["sentence"] in g["sentences"] for g in groups)))
            x.append(sentence_features(c))
    return fit_linear(x, y)


def design(data, ranker, docs, context, polarity):
    return [features(ranker, r, row["claim"], docs, r["window"], context, polarity)
            for r, row in data]


@torch.no_grad()
def neural_logits(block, data):
    return block(torch.cat([r["states"] for r, _ in data])).reshape(-1, 2, 3).cpu().numpy()


def configurations():
    for context, polarity in [(False, False), (True, False), (True, True), (False, True)]:
        for weight in [1., 1.4, 1.8]:
            for mix in [0., .5]:
                yield context, polarity, weight, mix


def validate(data, model, docs):
    results = {key: [] for key in configurations()}
    truth = []
    for fold, (fit, val) in enumerate(folds(data)):
        print("Fold", fold+1, len(fit), len(val), flush=True)
        ranker = train_ranker(fit)
        block = train_block(model, fit)
        neural = neural_logits(block, val)
        truth.extend(labels(val))
        for context, polarity in [(False, False), (True, False), (True, True), (False, True)]:
            args = (ranker, docs, context, polarity)
            x = [p[0] for p in design(fit, *args)]
            z = [p[0] for p in design(val, *args)]
            for weight in [1., 1.4, 1.8]:
                raw = linear(weighted_head(x, labels(fit), weight), z)
                for mix in [0., .5]:
                    pred = raw + mix*neural[:, :1+int(context)].mean(1)
                    results[context, polarity, weight, mix].extend(pred.argmax(1))
    table = {key:summary(np.array(truth), np.array(pred)) for key, pred in results.items()}
    # Demand competitive accuracy first, then balance accuracy with contradiction F1.
    best_acc = max(r["accuracy"] for r in table.values())
    eligible = [k for k, r in table.items() if r["accuracy"] >= best_acc-.015]
    winner = max(eligible, key=lambda k: (table[k]["accuracy"] + table[k]["f1"],
                                          table[k]["macro_f1"]))
    for k, r in table.items():
        print(k, *(round(r[m], 4) for m in ["accuracy", "recall", "precision", "f1"]))
    return winner, {str(k): r for k, r in table.items()}


def prepare():
    sources = json.loads((ROOT/"sources.json").read_text())
    if any(digest(p) != h for p,h in expected_files(sources).items()):
        raise ValueError("Regenerate context cache")
    model = nli(NLI)[1]
    train, held = split()
    fit, hold = cached("fit", train), cached("held", held)
    load_cache("fit", fit, model)
    load_cache("held", hold, model)
    val, cal = partition(hold)
    return fit+val, cal, model, documents()


def search():
    data, _, model, docs = prepare()
    winner, table = validate(data, model, docs)
    print("Selected", winner)
    Path("reports/v3-search.json").write_text(json.dumps(dict(winner=winner, cv=table), indent=2)+"\n")


if __name__ == "__main__":
    search()
