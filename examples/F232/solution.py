import torch
from torch import nn


@torch.no_grad()
def narrow(first, second, keep):
    if first.out_features != second.in_features:
        raise ValueError("incompatible layers")
    if not keep or len(set(keep)) != len(keep):
        raise ValueError("expected distinct surviving channels")
    if min(keep) < 0 or max(keep) >= first.out_features:
        raise ValueError("channel out of range")
    opts = dict(device=first.weight.device, dtype=first.weight.dtype)
    a = nn.Linear(first.in_features, len(keep), **opts)
    b = nn.Linear(len(keep), second.out_features, **opts)
    a.weight.copy_(first.weight[keep])
    a.bias.copy_(first.bias[keep])
    b.weight.copy_(second.weight[:, keep])
    b.bias.copy_(second.bias)
    return nn.Sequential(a, nn.ReLU(), b)
