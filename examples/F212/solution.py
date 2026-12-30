import torch
import torch.nn.functional as F


def targets(source, candidates):
    matches = (source[:, None] == candidates[None, :]).float()
    n = matches.sum(dim=1, keepdim=True)
    if not len(source) or (n == 0).any():
        raise ValueError("each query needs at least one match")
    return matches / n


def score_loss(logits, images, texts):
    a = targets(images, texts)
    b = targets(texts, images)
    return 0.5 * (F.cross_entropy(logits, a) + F.cross_entropy(logits.T, b))
