import torch
from torch import nn


class Adapter(nn.Module):
    def __init__(self, layer, rank):
        super().__init__()
        self.base = layer
        w = layer.weight
        self.A = nn.Parameter(w.new_empty(rank, layer.in_features))
        self.B = nn.Parameter(w.new_zeros(layer.out_features, rank))
        nn.init.normal_(self.A, std=0.02)

    def forward(self, x):
        return self.base(x) + (x @ self.A.T) @ self.B.T


def attach(net, paths, rank=2):
    if not paths or len(set(paths)) != len(paths) or rank < 1:
        raise ValueError("check paths and rank")
    layers = dict(net.named_modules())
    for name in paths:
        if not name or not isinstance(layers.get(name), nn.Linear):
            raise ValueError(name)
    adapters = {name: Adapter(layers[name], rank) for name in paths}
    net.requires_grad_(False)
    for name, adapter in adapters.items():
        parent, _, leaf = name.rpartition(".")
        setattr(layers[parent], leaf, adapter)
    return {n for n, p in net.named_parameters() if p.requires_grad}
