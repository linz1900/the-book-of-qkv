import math
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa


def cross(target, source, matrices, valid):
    if not valid.any():
        raise ValueError("need at least one valid source position")
    wq, wk, wv = matrices
    q = target @ wq
    k = source @ wk
    v = source @ wv
    scores = (q @ k.T) / math.sqrt(q.size(-1))
    a = scores.masked_fill(~valid[None, :], -torch.inf).softmax(-1)
    return a, a @ v
