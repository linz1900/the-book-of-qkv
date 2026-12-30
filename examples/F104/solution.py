import math
import torch


def temperature(scores, t):
    if not math.isfinite(t) or t <= 0:
        raise ValueError("temperature must be positive and finite")
    z = scores.double()
    if z.ndim != 1 or not z.numel() or not torch.isfinite(z).all():
        raise ValueError("expected one nonempty finite score vector")
    return ((z - z.max()) / t).softmax(0)
