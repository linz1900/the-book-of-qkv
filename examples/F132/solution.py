import torch
from torch import nn


def paths(x, drop):
    identity = torch.eye(x.shape[-1], dtype=x.dtype, device=x.device)
    base = x @ identity
    low = (drop(x) @ identity) @ identity
    return base, low, base + low
