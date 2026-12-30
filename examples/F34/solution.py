import torch
from torch import nn


def per_token(x, eps=1e-5):
    z = x - x.mean(dim=-1, keepdim=True)
    return z / (z.square().mean(dim=-1, keepdim=True) + eps).sqrt()


x = torch.arange(24.0).reshape(2, 3, 4)
y = x.clone()
y[0, 1] += 100
by_token = nn.LayerNorm(4, elementwise_affine=False)
joint = nn.LayerNorm((3, 4), elementwise_affine=False)
