"""Construct auditable passages without consulting labels or citation annotations."""


def passages(docs, ranked):
    """Combine the best same-paper candidates, filling short lists with neighbors."""
    groups = {}
    for doc, i in ranked:
        indices = groups.setdefault(doc, [])
        if i not in indices:
            indices.append(i)
    result = []
    for doc, indices in list(groups.items())[:2]:
        lines = docs[doc]["abstract"]
        anchor = indices[0]
        for i in (anchor-1, anchor+1, len(lines)-1):
            if 0 <= i < len(lines) and i not in indices:
                indices.append(i)
        chosen = sorted(indices[:3])
        result.append(dict(doc_id=doc, sentence_ids=chosen,
                           text=" ".join(lines[i].strip() for i in chosen)))
    return result


def paper(docs, lexical, ranks, claim):
    doc = ranks["hybrid"][0]
    source = docs[doc]
    lines = source["abstract"]
    ids = sorted({*lexical.candidates(claim, source, limit=3), len(lines)-1})
    return dict(doc_id=doc, sentence_ids=ids,
                text=" ".join([source["title"].strip(), *(lines[i].strip() for i in ids)]))
