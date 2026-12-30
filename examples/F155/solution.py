import torch


def returns_to_go(reward, valid, gamma):
    if not 0 <= gamma <= 1 or reward.shape != valid.shape:
        raise ValueError("bad discount or mask")
    r = reward.double()
    out = torch.zeros_like(r)
    future = r.new_zeros(r.size(0))
    for t in reversed(range(r.size(1))):
        future = torch.where(valid[:, t], r[:, t] + gamma * future, 0.0)
        out[:, t] = future
    return out
