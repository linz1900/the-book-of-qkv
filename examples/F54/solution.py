import math
import torch


def cosine(updates=5, accumulation=3):
    if updates < 2 or accumulation < 1:
        raise ValueError("need two endpoints and positive accumulation")
    w = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float64))
    opt = torch.optim.SGD([w], lr=0.11)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=updates - 1, eta_min=0.01
    )
    log = []
    for i in range(updates):
        opt.zero_grad(set_to_none=True)
        for _ in range(accumulation):
            (w / accumulation).backward()
        log.append(((i + 1) * accumulation, opt.param_groups[0]["lr"]))
        opt.step()
        if i + 1 < updates:
            sched.step()
    return log
