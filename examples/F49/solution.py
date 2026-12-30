import math
import torch


def trace(decoupled, lam, gradients):
    p = torch.nn.Parameter(torch.tensor(2.0, dtype=torch.float64))
    if decoupled:
        opt = torch.optim.AdamW([p], lr=0.1, weight_decay=lam)
    else:
        opt = torch.optim.Adam([p], lr=0.1, weight_decay=0.0)
    rows = []
    for g in gradients:
        opt.zero_grad(set_to_none=True)
        loss = g * p
        if not decoupled:
            loss = loss + lam * p.square() / 2
        loss.backward()
        opt.step()
        s = opt.state[p]
        rows.append((p.item(), s["exp_avg"].item(), s["exp_avg_sq"].item()))
    return rows
