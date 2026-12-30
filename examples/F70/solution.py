import math
import torch
from torch import nn


def trace(f, steps=3):
    if not 0 < f < 1:
        raise ValueError("a finite sigmoid bias needs 0 < f < 1")
    cell = nn.LSTMCell(1, 1)
    with torch.no_grad():
        for p in cell.parameters():
            p.zero_()
        # Gate order is i, f, g, o. Each input is one.
        cell.weight_ih[2, 0] = math.atanh(0.4)
        cell.bias_ih[1] = math.log(f / (1 - f))
    x = torch.ones(1, 1)
    h, c = torch.zeros_like(x), torch.ones_like(x)
    states = []
    for _ in range(steps):
        h, c = cell(x, (h, c))
        states.append(torch.cat((c, h), dim=-1))
    return torch.cat(states)
