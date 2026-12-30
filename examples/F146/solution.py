import torch
from torch.nn.functional import softplus


def inspect_pair(a, b, coefficient=0.0):
    x, y = torch.tensor([a, b], dtype=torch.float64)
    gap = x - y
    likelihood_loss = softplus(-gap)
    total = likelihood_loss + coefficient * (x + y).square()
    return gap.sigmoid().item(), likelihood_loss.item(), total.item()
