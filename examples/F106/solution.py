import torch


def nucleus(probs, p):
    if not 0 < p <= 1:
        raise ValueError("expected 0 < p <= 1")
    x = probs.double()
    if x.ndim != 1 or not torch.isfinite(x).all() or (x < 0).any():
        raise ValueError("expected nonnegative finite probabilities")
    if not torch.isclose(x.sum(), x.new_tensor(1.0), atol=1e-8, rtol=1e-6):
        raise ValueError("probabilities must sum to one")
    order = x.argsort(descending=True, stable=True)
    mass = x[order].cumsum(0)
    cutoff = torch.searchsorted(mass, mass[-1] * p, right=False)
    keep = order[: int(cutoff) + 1]
    result = torch.zeros_like(x)
    result[keep] = x[keep] / x[keep].sum()
    return keep.tolist(), result
