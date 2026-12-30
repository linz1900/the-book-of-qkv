import torch


def compare(scores, allowed):
    if not allowed.any(-1).all():
        raise ValueError("expected a visible key in each row")
    before = scores.masked_fill(~allowed, -torch.inf).softmax(-1)
    after = scores.softmax(-1).masked_fill(~allowed, 0.0)
    mass = after.sum(-1, keepdim=True)
    repaired = None if (mass == 0).any() else after / mass
    return before, after, repaired
