import torch
from torch import nn


def expert():
    return nn.Sequential(
        nn.Linear(4, 6, bias=False), nn.ReLU(), nn.Linear(6, 4, bias=False)
    )


def count(*modules):
    weights = {p for m in modules for p in m.parameters()}
    return sum(p.numel() for p in weights)


def active(x, router, shared, pool, k):
    if not 1 <= k <= len(pool):
        raise ValueError("invalid top-k")
    ids = router(x).topk(k).indices.unique().tolist()
    return count(router, shared, *(pool[i] for i in ids))
