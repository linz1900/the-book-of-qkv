import math
import torch


def project(x):
    wq = x.new_tensor([[1.0], [-1.0], [1.0]])
    wk = x.new_tensor([[math.log(2)], [0.0], [0.0]])
    wv = x.new_tensor([[4.0, 0.0], [0.0, 8.0], [4.0, 4.0]])
    return x @ wq, x @ wk, x @ wv


def read(q, k, v):
    scores = (q @ k.T) / math.sqrt(q.size(-1))
    allowed = torch.ones_like(scores, dtype=torch.bool).tril()
    weights = scores.masked_fill(~allowed, -torch.inf).softmax(-1)
    return weights, weights @ v
