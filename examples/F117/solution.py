import torch


def derivative(scale, half_path=True, lose_coefficient=False):
    if not 0 < scale < float("inf"):
        raise ValueError("invalid scale")
    x = torch.tensor(1.0, requires_grad=True)
    y = x.half().float() if half_path else x
    coeff = torch.tensor(1e-8)
    if lose_coefficient:
        coeff = coeff.half().float()
    loss = y * coeff
    (scale * loss).backward()
    return x.grad.item() / scale
