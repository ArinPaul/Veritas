"""Pair the first retrieval candidate with its local context and encode both views."""
import torch

from engine import DEVICE


def views(docs, record):
    c = record["candidates"][0]
    doc = docs[c["doc"]]
    i = c["sentence"]
    sentences = doc["abstract"]
    window = " ".join(sentences[max(0, i-1):i+2])
    return [sentences[i], doc["title"] + ". " + window]


@torch.no_grad()
def encode_views(pair, texts, claims):
    tokenizer, model = pair
    batch = tokenizer(texts, claims, truncation=True, padding=True,
                      max_length=256, return_tensors="pt").to(DEVICE)
    output = model.base_model(**batch, output_hidden_states=True)
    hidden = output.hidden_states[-2]
    logits = model.classifier(output.last_hidden_state)
    return hidden, batch.attention_mask, logits
