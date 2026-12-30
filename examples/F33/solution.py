import torch
from torch import nn


def first(bn, other):
    return bn(torch.tensor([[2.0], [other]]))[0, 0].item()


bn = nn.BatchNorm1d(1, affine=False)
lo, hi = first(bn, 4.0), first(bn, 0.0)
