import torch


def reductions(ratio, advantage, mask):
    if mask.shape != ratio.shape or advantage.shape != ratio.shape[:1]:
        raise ValueError("expected one advantage per row")
    lengths = mask.sum(1)
    if (lengths == 0).any():
        raise ValueError("empty response")
    a = advantage.detach()[:, None]
    loss = -torch.minimum(ratio * a, ratio.clamp(0.8, 1.2) * a)
    total = loss.masked_fill(~mask, 0.0).sum(1)
    return (total / lengths).mean(), total.sum() / lengths.sum()
