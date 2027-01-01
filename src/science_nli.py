"""Adapt the final DeBERTa feed-forward sublayer, pooler and classifier to SciFact."""
import copy

import torch
from torch import nn

from engine import pairs


class ScientificNLI(nn.Module):
    def __init__(self, model):
        super().__init__()
        last = model.base_model.encoder.layer[-1]
        self.intermediate = copy.deepcopy(last.intermediate)
        self.output = copy.deepcopy(last.output)
        self.pooler = copy.deepcopy(model.pooler)
        self.dropout = copy.deepcopy(model.dropout)
        self.classifier = copy.deepcopy(model.classifier)

    def forward(self, state):
        hidden = self.output(self.intermediate(state),state)
        pooled = self.pooler(hidden[:,None])
        return self.classifier(self.dropout(pooled))[:,[2,0,1]]


@torch.no_grad()
def encode(model,texts,claims):
    captured = []
    layer = model[1].base_model.encoder.layer[-1].intermediate
    handle = layer.register_forward_pre_hook(lambda _,args: captured.append(args[0][:,0].clone()))
    try:
        logits = pairs(model,texts,claims)[:,[2,0,1]]
    finally:
        handle.remove()
    return captured[0],logits


def candidates(ranked,overview):
    return list(dict.fromkeys([*map(tuple,ranked),
        *((overview["doc_id"],i) for i in overview["sentence_ids"])]))
