import torch
from torch import nn


def budget_width(m, multiple):
    if min(m, multiple) <= 0:
        raise ValueError("expected positive dimensions")
    h = (2 * m // (3 * multiple)) * multiple
    if h == 0:
        raise ValueError("no positive aligned width fits")
    return h


class SwiGLU(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.content = nn.Linear(d, h, bias=False)
        self.gate = nn.Linear(d, h, bias=False)
        self.down = nn.Linear(h, d, bias=False)

    def forward(self, x):
        gated = self.content(x) * torch.nn.functional.silu(self.gate(x))
        return self.down(gated)


def count(module):
    return sum(p.numel() for p in module.parameters())
