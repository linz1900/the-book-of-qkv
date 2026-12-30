import torch
from torch import nn


def scan(x, h0=0.0):
    h = x.new_tensor(h0)
    states = []
    for token in x:
        h = torch.tanh(token + 0.5 * h)
        states.append(h)
    return torch.stack(states)
