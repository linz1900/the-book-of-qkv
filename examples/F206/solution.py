import math
import torch
import torch.nn.functional as F


def per_view_loss(features, ids, temperature=1.0):
    if not (0 < temperature < float("inf")):
        raise ValueError("positive finite temperature required")
    if ids.shape != (len(features),) or not len(features):
        raise ValueError("one ID per feature required")
    if (features.norm(dim=1) == 0).any():
        raise ValueError("cosine needs nonzero vectors")
    z = F.normalize(features, dim=1)
    logits = z @ z.T / temperature
    same = ids[:, None] == ids[None, :]
    same.fill_diagonal_(False)
    if not (same.sum(1) == 1).all():
        raise ValueError("expected a single positive")
    logits.fill_diagonal_(-torch.inf)
    return F.cross_entropy(logits, same.long().argmax(1), reduction="none")
