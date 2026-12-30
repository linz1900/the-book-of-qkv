import torch
import torch.nn.functional as F


def aligned_loss(scores, targets):
    if scores.shape[:2] != targets.shape:
        raise ValueError("one target per score row")
    return F.cross_entropy(scores.transpose(1, 2), targets, reduction="none")


def shifting_loss(scores, labels):
    return aligned_loss(scores[:, :-1], labels[:, 1:])
