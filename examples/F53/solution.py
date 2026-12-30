import math
import torch


def warmup(steps=10):
    p = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float64))
    opt = torch.optim.SGD([p], lr=0.1)
    sched = torch.optim.lr_scheduler.LinearLR(
        opt, start_factor=0.2, end_factor=1.0, total_iters=4
    )
    log = []
    for t in range(1, steps + 1):
        p.grad = torch.ones_like(p)
        used = opt.param_groups[0]["lr"]
        old = p.item()
        opt.step()
        log.append((t, used, old - p.item()))
        sched.step()
    return log
