import torch
from torch.nn import functional as F


def curve(fn, x):
    y = fn(x)
    (dy,) = torch.autograd.grad(y.sum(), x)
    return y.detach(), dy


x = torch.linspace(-2, 2, 9, dtype=torch.float64, requires_grad=True)
g, dg = curve(lambda v: F.gelu(v, approximate="none"), x)
s, ds = curve(F.silu, x)
print(torch.stack([x.detach(), g, dg, s, ds], dim=1))
