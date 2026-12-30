import torch
import torch.nn.functional as F


def token_mean(z, labels, weights=None, ignore=-100):
    valid = labels != ignore
    y = labels[valid]
    if not y.numel():
        return None
    denom = y.numel() if weights is None else weights[y].sum()
    if denom == 0:
        return None
    total = F.nll_loss(
        z[valid].log_softmax(-1), y, weight=weights, reduction="sum"
    )
    return total / denom
