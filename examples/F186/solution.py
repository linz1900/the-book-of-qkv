import torch


def route(scores, k):
    if not 1 <= k <= scores.size(-1) or not scores.isfinite().all():
        raise ValueError("need finite scores and a valid k")
    ids = torch.argsort(scores, dim=-1, descending=True, stable=True)[..., :k]
    return ids, scores.gather(-1, ids).softmax(-1)
