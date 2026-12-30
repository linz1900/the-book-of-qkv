import math
import torch


def sample_stats(width, count=16000):
    rng = torch.Generator().manual_seed(100 + width)
    q = torch.randn(count, width, generator=rng)
    k = torch.randn(count, width, generator=rng)
    scores = (q * k).sum(-1)
    return [
        float(s.std())
        for s in (scores, scores / math.sqrt(width), scores / width)
    ]
