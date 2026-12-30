import math
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa


def attend(x, projections, out, allowed, heads=2):
    b, t, d = x.shape
    if d % heads:
        raise ValueError("head width must be integral")
    width = d // heads

    def split(w):
        return (x @ w).reshape(b, t, heads, width).transpose(1, 2)

    q, k, v = [split(w) for w in projections]
    scores = q @ k.transpose(-2, -1) / math.sqrt(width)
    weights = scores.masked_fill(~allowed, -torch.inf).softmax(-1)
    pieces = weights @ v
    joined = pieces.transpose(1, 2).reshape(b, t, d)
    return joined @ out, weights, joined
