import torch
from torch.nn.functional import embedding


def lookup_grad(ids, upstream, scale=False):
    table = torch.ones(4, 2, requires_grad=True)
    y = embedding(ids, table, padding_idx=0, scale_grad_by_freq=scale)
    y.backward(upstream)
    return y.detach(), table.grad
