import torch


def retrieve(scores):
    if scores.ndim != 2 or not scores.numel() or not scores.isfinite().all():
        raise ValueError("expected a finite, nonempty score matrix")
    return scores.argmax(dim=1), scores.argmax(dim=0)
