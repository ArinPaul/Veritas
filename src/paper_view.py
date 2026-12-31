"""A compact document premise, independent of annotated evidence."""
def paper_view(docs, lexical, ranks, claim):
    doc = docs[ranks["hybrid"][0]]
    lines = doc["abstract"]
    indices = set(lexical.candidates(claim, doc, limit=3))
    indices.add(len(lines)-1)
    return " ".join([doc["title"].strip(), *(lines[i].strip() for i in sorted(indices))])
