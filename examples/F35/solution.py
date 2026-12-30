import torch
from torch import nn


def rms(x, eps=1e-5):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


x = torch.tensor([[1.0, 2.0, 3.0]])
ln = nn.LayerNorm(3, eps=1e-5, elementwise_affine=False)
rn = nn.RMSNorm(3, eps=1e-5, elementwise_affine=False)
