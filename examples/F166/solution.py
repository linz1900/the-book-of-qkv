import torch


def group_advantage(reward, correction=0, eps=1e-6):
    r = torch.as_tensor(reward, dtype=torch.float64).detach()
    if r.ndim != 2 or r.size(1) < 2 or correction not in (0, 1):
        raise ValueError("expected groups of two or more")
    if eps <= 0 or not torch.isfinite(r).all():
        raise ValueError("bad reward or epsilon")
    mean = r.mean(dim=1, keepdim=True)
    std = r.std(dim=1, correction=correction, keepdim=True)
    return (r - mean) / (std + eps)
