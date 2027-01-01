"""Retrieve and score plausible sentences without access to labels or citations."""
import numpy as np
import torch

from engine import Engine, NLI, encode, fuse, nli, pairs, passage, tokens


class Extractor(Engine):
    def __init__(self, checkpoint):
        super().__init__(checkpoint)
        self.base = nli(NLI)

    @torch.inference_mode()
    def extract(self, claim):
        sparse = self.lexical.search(claim)
        sim = np.einsum("ij,j->i", self.vectors, encode(self.encoder, [claim])[0])
        if not np.isfinite(sim).all():
            raise ValueError("Invalid dense scores")
        dense = [self.keys[i] for i in np.argsort(-sim)[:50]]
        hybrid = fuse(sparse, dense)[:10]
        words = set(tokens(claim))
        def weight(ws):
            return sum(self.lexical.idf.get(w, 1) for w in sorted(ws))

        def coverage(text):
            return weight(words.intersection(tokens(text))) / max(weight(words), 1e-6)

        candidates = []
        for rank, key in enumerate(hybrid[:4]):
            doc = self.docs[key]
            abstract = doc["abstract"]
            features = [1/(rank+1), float(sim[self.keys.index(key)]),
                        coverage(passage(doc)), coverage(doc["title"]),
                        1/(1+sparse.index(key)) if key in sparse else 0,
                        1/(1+dense.index(key)) if key in dense else 0]
            for j, i in enumerate(self.lexical.candidates(claim, doc, limit=4 if rank < 2 else 2)):
                text = abstract[i]
                features_i = features + [coverage(text), i/max(len(abstract)-1, 1),
                                         float(i == len(abstract)-1), float(i == 0),
                                         len(tokens(text)), 1/(j+1)]
                candidates.append(dict(doc=key, sentence=i, features=features_i))
        texts = [self.docs[c["doc"]]["abstract"][c["sentence"]] for c in candidates]
        scores = pairs(self.ranker, [claim]*len(texts), texts).flatten().tolist()
        for c, score in zip(candidates, scores):
            c["features"].append(score)
        # Keep three candidates overall, combining lexical and semantic evidence.
        candidates.sort(key=lambda c: c["features"][-1] + 3*c["features"][0]
                        + 2*c["features"][7] + 2*c["features"][6], reverse=True)
        best = candidates[:3]
        texts = [self.docs[c["doc"]]["abstract"][c["sentence"]] for c in best]
        claims = [claim] * len(best)
        base = pairs(self.base, texts, claims).tolist()
        # Ensemble releases share one checkpoint. Earlier models have a distinct tuned head.
        tuned = base if self.base is self.classifier else pairs(self.classifier, texts, claims).tolist()
        for c, original, adapted in zip(best, base, tuned, strict=True):
            c["base"] = original
            c["tuned"] = adapted.copy()
        return dict(candidates=best, ranks=dict(bm25=sparse[:10], dense=dense[:10], hybrid=hybrid))
