import torch


def trace(clear_between=False, clear_before_step=False):
    p = torch.nn.Parameter(torch.tensor(2.0, dtype=torch.float64))
    opt = torch.optim.SGD([p], lr=0.1)
    records = []

    def log(stage):
        g = None if p.grad is None else p.grad.item()
        records.append((stage, p.item(), g))

    log("start")
    opt.zero_grad(set_to_none=True)
    log("cleared")
    for i in range(2):
        if i and clear_between:
            opt.zero_grad(set_to_none=True)
        (p.square() / 2).backward()
        log("backward")
    if clear_before_step:
        opt.zero_grad(set_to_none=True)
    log("before step")
    opt.step()
    log("after step")
    opt.zero_grad(set_to_none=True)
    log("end")
    return records
