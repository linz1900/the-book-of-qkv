import torch
from torch import nn


@torch.no_grad()
def follow(block, encoded, rounds, inject):
    h = encoded
    states, changes = [], []
    for r in range(rounds):
        old = h
        feed = h + encoded if inject and r > 0 else h
        h = block(feed)
        states.append(h)
        changes.append((h - old).square().mean().sqrt().item())
    return states, changes
