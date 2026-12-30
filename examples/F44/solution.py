import torch


@torch.no_grad()
def sgd_step(params, lr):
    if lr < 0:
        raise ValueError("negative learning rate")
    for p in params:
        if p.grad is not None:
            p.add_(p.grad, alpha=-lr)


def parameters():
    return [
        torch.nn.Parameter(torch.tensor(x, dtype=torch.float64))
        for x in (1.0, 0.0, 7.0)
    ]
