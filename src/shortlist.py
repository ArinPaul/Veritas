"""Label-free v5 candidates. Keep the v4 front three and compare equal-size expansions."""
from engine import tokens


def key(c):
    return c["doc"], c["sentence"]


def pool(docs, lexical, claim, ranks):
    words = set(tokens(claim))
    def overlap(text):
        return sum(lexical.idf.get(w, 1.) for w in sorted(words.intersection(tokens(text))))
    denominator = max(overlap(claim), 1e-6)
    candidates = []
    for rank, doc in enumerate(ranks["hybrid"][:4]):
        paper = docs[doc]
        title = overlap(paper["title"]) / denominator
        lines = paper["abstract"]
        order = lexical.candidates(claim, paper, len(lines))
        for j, i in enumerate(order):
            line = lines[i]
            ws = tokens(line)
            section = ws[0] if ws else ""
            method = int(section in {"background", "objective", "objectives", "purpose", "methods", "design"})
            result = int(section in {"results", "conclusion", "conclusions", "findings"})
            pos = i/max(len(lines)-1, 1)
            cov = overlap(line)/denominator
            features = [1/(rank+1), title, cov, pos, 1/(len(lines)-i), int(i == 0),
                        int(i == len(lines)-1), len(ws), 1/(1+j), method, result,
                        int(any(w.isdigit() for w in ws)), cov*title, cov/(1+rank)]
            # Deterministic alternative to the global cross-encoder sort.
            priority = 2/(1+rank) + 3*cov + title + pos + .5*result - method
            candidates.append(dict(doc=doc, sentence=i, features=features, priority=priority,
                                   original=j < (4 if rank < 2 else 2)))
    return candidates


def cross_inputs(candidates):
    extra = sorted(candidates, key=lambda c: -c["priority"])[:6]
    return [c for c in candidates if c["original"] or c in extra]


def select(candidates, scores, anchors):
    for c, value in zip(candidates, scores, strict=True):
        f = c["features"]
        c["cross"] = value
        c["retrieval"] = value + 3*f[0] + 2*f[3] + 2*f[2]
    # Preserve exact v4 IDs even when batch padding changes a near tie.
    lookup = {key(c):c for c in candidates}
    front = [lookup[key(c)] for c in anchors]
    remainder = [c for c in candidates if c["original"] and c not in front]
    legacy = front + sorted(remainder, key=lambda c: -c["retrieval"])[:3]
    extras = sorted((c for c in candidates if c not in legacy[:3]), key=lambda c: -c["priority"])
    return {"original": legacy, "expanded": legacy[:3] + extras[:3]}
