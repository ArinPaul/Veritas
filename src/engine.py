"""Corpus-scoped claim verification. All models are loaded from local snapshots."""
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

DENSE = Path("models/1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
RANK = Path("models/233902d25c440f23af6f7d6e94d2946bac0bee0a")
NLI = Path("models/b95119ce93d3e065de6214e38cd4a97b0f2f2c6d")
CORPUS = Path("data/corpus.jsonl")
DEVICE = os.getenv("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(int(os.getenv("THREADS", "4")))
LABELS = ["CONTRADICT", "SUPPORT", "NEI"]


def digest(path):
    # Release manifests use flat module names, including inside Docker and MLflow bundles.
    source = Path(path)
    if source.parent == Path(".") and source.suffix == ".py":
        source = Path(__file__).with_name(source.name)
    return hashlib.sha256(source.read_bytes()).hexdigest()


def rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def documents():
    return {str(d["doc_id"]): d for d in rows(CORPUS) if d["abstract"]}


def passage(doc):
    return " ".join([doc["title"], *doc["abstract"]])


def load(path, dense=False):
    cls = AutoModel if dense else AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = cls.from_pretrained(path, local_files_only=True, use_safetensors=True)
    return tok, model.to(DEVICE).eval()


@torch.inference_mode()
def encode(pair, texts):
    tok, model = pair
    vectors = []
    for i in range(0, len(texts), 32):
        batch = tok(texts[i:i+32], padding=True, truncation=True,
                    max_length=256, return_tensors="pt").to(DEVICE)
        mask = batch.attention_mask.unsqueeze(-1)
        summed = (model(**batch).last_hidden_state * mask).sum(1)
        vectors.append(torch.nn.functional.normalize(summed).cpu().numpy())
    return np.concatenate(vectors)


def index_path():
    return Path(f"data/{digest(CORPUS)}-{DENSE.name}.npy")


def build():
    vectors = encode(load(DENSE, True), [passage(d) for d in documents().values()])
    np.save(index_path(), vectors)
    print(index_path(), vectors.shape)


def tokens(text):
    return re.findall(r"\w+", text.lower())


class BM25:
    def __init__(self, docs):
        self.postings = defaultdict(list)
        counts = {key: Counter(tokens(passage(doc))) for key, doc in docs.items()}
        avg = sum(sum(c.values()) for c in counts.values()) / len(counts)
        for key, count in counts.items():
            norm = 1.5 * (0.25 + 0.75 * sum(count.values()) / avg)
            for word, freq in count.items():
                self.postings[word].append((key, 2.5 * freq / (freq + norm)))
        self.idf = {w: math.log((len(docs)+1)/(len(p)+0.5))
                    for w, p in self.postings.items()}

    def search(self, query):
        scores = Counter()
        for word in sorted(set(tokens(query))):
            for key, weight in self.postings.get(word, ()):
                scores[key] += self.idf[word] * weight
        return [key for key, _ in scores.most_common(50)]

    def candidates(self, claim, doc, limit=2):
        words = set(tokens(claim))
        def score(i):
            sent = tokens(doc["abstract"][i])
            return sum(self.idf.get(w, 0) for w in sorted(words.intersection(sent))) / (10+len(sent))**0.4
        return sorted(range(len(doc["abstract"])), key=score, reverse=True)[:limit]


def fuse(*lists):
    scores = Counter()
    for ranking in lists:
        for i, key in enumerate(ranking, 1):
            scores[key] += 1 / (60+i)
    return [key for key, _ in scores.most_common()]


def split():
    train, calibration = [], []
    for row in rows("data/claims_train.jsonl"):
        # Group related claims by cited papers.
        ids = sorted(row["cited_doc_ids"])
        (calibration if min(ids) % 5 == 0 else train).append(row)
    held = {i for r in calibration for i in r["cited_doc_ids"]}
    return [r for r in train if held.isdisjoint(r["cited_doc_ids"])], calibration


def gold(row):
    return next((group[0]["label"] for group in row["evidence"].values()), "NEI")


def nli(path):
    pair = load(path)
    if [pair[1].config.id2label[i] for i in range(3)] != ["contradiction", "entailment", "neutral"]:
        raise ValueError("Unexpected NLI label order")
    return pair


def pairs(pair, premises, hypotheses):
    tok, model = pair
    batch = tok(premises, hypotheses, padding=True, truncation=True,
                max_length=256, return_tensors="pt").to(DEVICE)
    return model(**batch).logits


def train(out):
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    docs = documents()
    lexical = BM25(docs)
    examples = []
    fit, held = split()
    for row in fit:
        claim = row["claim"]
        if row["evidence"]:
            for key, groups in row["evidence"].items():
                for group in groups:
                    text = " ".join(docs[key]["abstract"][i] for i in group["sentences"])
                    examples.append((text, claim, LABELS.index(group["label"])))
        else:
            doc = docs[str(row["cited_doc_ids"][0])]
            i = lexical.candidates(claim, doc)[0]
            examples.append((doc["abstract"][i], claim, 2))

    print(len(fit), len(held), len(examples), flush=True)
    tok, model = nli(NLI)
    model.base_model.requires_grad_(False)
    model.base_model.encoder.layer[-1].requires_grad_(True)
    model.train()
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=2e-5)
    for epoch in range(2):
        order = torch.randperm(len(examples)).tolist()
        losses = []
        for i in range(0, len(order), 8):
            a, b, y = zip(*(examples[j] for j in order[i:i+8]))
            optimizer.zero_grad()
            logits = pairs((tok, model), list(a), list(b))
            loss = torch.nn.functional.cross_entropy(logits, torch.tensor(y, device=DEVICE))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
        print(epoch+1, np.mean(losses), flush=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)


class Engine:
    def __init__(self, checkpoint):
        self.docs = documents()
        self.keys = list(self.docs)
        self.lexical = BM25(self.docs)
        self.vectors = np.load(index_path())
        if self.vectors.shape != (len(self.docs), 384):
            raise ValueError("Index shape mismatch")
        self.encoder = load(DENSE, True)
        self.ranker = load(RANK)
        self.classifier = nli(checkpoint)

    @torch.inference_mode()
    def predict(self, claim):
        sparse = self.lexical.search(claim)
        similarity = np.einsum("ij,j->i", self.vectors, encode(self.encoder, [claim])[0])
        if not np.isfinite(similarity).all():
            raise ValueError("Invalid dense scores")
        dense = [self.keys[i] for i in np.argsort(-similarity)[:50]]
        hybrid = fuse(sparse, dense)[:10]
        candidates = [(key, i, self.docs[key]["abstract"][i]) for key in hybrid
                      for i in self.lexical.candidates(claim, self.docs[key])]
        scores = pairs(self.ranker, [claim]*len(candidates), [c[2] for c in candidates])
        key, i, sentence = candidates[int(scores.argmax())]
        logits = pairs(self.classifier, [sentence], [claim])[0].cpu().double().numpy()
        return logits, dict(doc_id=key, title=self.docs[key]["title"],
                            sentence_id=i, text=sentence), dict(
                                bm25=sparse[:10], dense=dense[:10], hybrid=hybrid)


def probabilities(x, temperature):
    x = np.asarray(x) / temperature
    exp = np.exp(x - x.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def nll(p, y):
    return -np.log(p[np.arange(len(y)), y].clip(1e-15)).mean()


def calibrate(x, y):
    return min(np.geomspace(0.1, 10, 401), key=lambda t: nll(probabilities(x, t), y))


def fingerprint(path):
    return {str(f): digest(f) for f in [CORPUS, index_path(), Path("engine.py"),
            *(p / name for p in (path, DENSE, RANK) for name in
              ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json"))]}
