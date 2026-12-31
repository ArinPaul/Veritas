"""Fine-tune the pointwise part of the last MiniLM transformer layer on cached CLS states."""
import copy

import torch
from torch import nn

from engine import pairs


class RankBlock(nn.Module):
    def __init__(self, model):
        super().__init__()
        layer = model.bert.encoder.layer[-1]
        self.intermediate = copy.deepcopy(layer.intermediate)
        self.output = copy.deepcopy(layer.output)
        self.pooler = copy.deepcopy(model.bert.pooler)
        self.classifier = copy.deepcopy(model.classifier)

    def forward(self, hidden):
        hidden = self.output(self.intermediate(hidden), hidden)
        return self.classifier(self.pooler(hidden[:, None])).squeeze(-1)


@torch.no_grad()
def encode_cls(ranker, claims, texts):
    # Capture the attention residual before the final feed-forward sublayer.
    states = []
    layer = ranker[1].bert.encoder.layer[-1].intermediate
    handle = layer.register_forward_pre_hook(lambda _, args: states.append(args[0][:, 0].clone()))
    try:
        logits = pairs(ranker, claims, texts).flatten()
    finally:
        handle.remove()
    return states[0], logits
