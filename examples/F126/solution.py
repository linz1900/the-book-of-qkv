import torch
from torch import nn
import torch.nn.functional as F


class LowRankLinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        if not isinstance(rank, int) or rank <= 0:
            raise ValueError("positive integer rank required")
        self.base = base.requires_grad_(False)
        w = base.weight
        self.A = nn.Parameter(w.new_empty(rank, base.in_features))
        self.B = nn.Parameter(w.new_zeros(base.out_features, rank))
        nn.init.normal_(self.A, std=0.1)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.scale * F.linear(
            F.linear(x, self.A), self.B
        )
