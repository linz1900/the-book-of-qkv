import torch


def top_k(scores, k):
    if scores.ndim != 1 or type(k) is not int or not 1 <= k <= scores.numel():
        raise ValueError("k must select between one and all entries")
    if not torch.isfinite(scores).all():
        raise ValueError("expected finite scores")
    z = scores.double()
    keep = z.argsort(descending=True, stable=True)[:k]
    filtered = torch.full_like(z, -torch.inf)
    filtered[keep] = z[keep]
    return filtered.softmax(0)
