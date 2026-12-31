"""V5 feature construction shared by grouped training and request-time inference."""
import numpy as np
import torch

from engine import digest, pairs, probabilities, tokens
from ensemble import EnsembleEngine, design_one, manifest as base_manifest
from fusion import linear
from paper_view import paper_view
from reasoning import cues
from shortlist import cross_inputs, key, pool, select
from strong import premises, score


def manifest(path):
    return {**base_manifest(path), **{f:digest(f) for f in ("shortlist.py", "paper_view.py", "v5.py")}}


def stem_set(text):
    # Match simple inflections without fitting a vocabulary on the evaluation set.
    return {w[:6] for w in tokens(text) if len(w) > 3}


def prepare(group, record, claim, docs):
    """Precompute ranker inputs, keeping all annotations out of the serving path."""
    words = stem_set(claim)
    original = {key(c): c for c in record["candidates"]}
    signals = np.asarray([c["nli"] for c in group])
    margins = signals[:, :2].max(1) - signals[:, 2]
    for c, margin in zip(group, margins, strict=True):
        doc, i = key(c)
        lines = docs[doc]["abstract"]
        text = lines[i]
        window = " ".join(lines[max(0, i-1):i+2])
        title = docs[doc]["title"]
        overlap = [len(words & stem_set(t))/max(len(words), 1) for t in (text, title, window)]
        probs = probabilities(c["nli"], 1.)
        base = original.get((doc,i), {}).get("base", [0.,0.,0.])
        c["vector"] = [*c["features"], c["cross"], *c["nli"], float(margin),
                       float(1-probs[2]), *overlap, *base, int((doc,i) in original),
                       max(base[:2])-base[2], float(margin - margins.mean())]
        c["cues"] = cues(claim, text)
    return group


def order(group, heads, pair_weight):
    vectors = [c["vector"] for c in group]
    point = linear(heads["point"], vectors)
    relevance = point[:,1]-point[:,0]
    if pair_weight:
        # A linear pairwise model ranks by the individual utility of each item.
        pair = linear(heads["pair"], vectors)
        relevance += pair_weight * (pair[:,1]-pair[:,0])
    idx = np.argsort(-relevance, kind="stable")
    return [group[i] for i in idx], relevance[idx]


def design(record, claim, docs, heads, mode, pair_weight, use_paper):
    group = record[mode]
    ranked, relevance = order(group, heads, pair_weight)
    original, _ = design_one(heads["base"], record, claim, docs, True, True)
    nli = np.asarray([c["nli"] for c in ranked])
    probs = probabilities(nli, 1.)
    weights = probabilities(relevance, 1.)
    best = ranked[0]
    features = [*original, *nli[0], *nli.mean(0), *nli.max(0), *(weights @ nli),
                *probs.max(0), *(weights @ probs), *best["cues"],
                float(relevance[0]), float(relevance[0]-relevance[1]),
                best["cross"], best["features"][2], best["features"][0]]
    if use_paper:
        features.extend(record["paper"])
    return features, ranked


class WiderEngine(EnsembleEngine):
    @torch.inference_mode()
    def predict(self, claim):
        cfg = self.config
        record = self.extract(claim)
        choices = cross_inputs(pool(self.docs, self.lexical, claim, record["ranks"]))
        def sentence(c):
            return self.docs[c["doc"]]["abstract"][c["sentence"]]
        # Already scored the original top three in extract().
        initial = {key(c):c["features"][-1] for c in record["candidates"]}
        mode = cfg["mode"]
        rest = [c for c in choices if key(c) not in initial]
        if mode == "expanded":
            rest = sorted(rest, key=lambda c: -c["priority"])[:3]
            choices = [c for c in choices if key(c) in initial] + rest
        values = pairs(self.ranker, [claim]*len(rest), [sentence(c) for c in rest]).flatten().tolist()
        initial.update({key(c):v for c,v in zip(rest, values, strict=True)})
        group = select(choices, [initial[key(c)] for c in choices], record["candidates"])[mode]
        # Tie-breaking and batch padding must never misalign logits with sentence IDs.
        context = premises(self.docs, record)[-1]
        texts = {key(c):sentence(c) for c in record["candidates"] + group}
        scores = score(self.strong, list(texts.values()), [claim]*len(texts))
        lookup = dict(zip(texts, scores, strict=True))
        record["scores"] = [lookup[key(c)] for c in record["candidates"]]
        record["scores"].extend(score(self.strong, [context], [claim]))
        for c in group:
            c["nli"] = lookup[key(c)]
        record[mode] = prepare(group, record, claim, self.docs)
        if cfg["use_paper"]:
            paper = paper_view(self.docs, self.lexical, record["ranks"], claim)
            record["paper"] = score(self.strong, [paper], [claim])[0]
        x, ranked = design(record, claim, self.docs, cfg["rankers"], mode,
                           cfg["pair_weight"], cfg["use_paper"])
        evidence = [dict(doc_id=c["doc"], sentence_id=c["sentence"],
                         title=self.docs[c["doc"]]["title"], text=sentence(c)) for c in ranked]
        first = record["candidates"][0]
        candidate = dict(**evidence[0], alternatives=evidence[1:],
                         context=dict(doc_id=first["doc"], text=context))
        if cfg["use_paper"]:
            candidate["paper_context"] = dict(doc_id=record["ranks"]["hybrid"][0], text=paper)
        return linear(cfg["head"], x), candidate, record["ranks"]
