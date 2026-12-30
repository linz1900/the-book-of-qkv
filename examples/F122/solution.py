import torch
from torch.nn.functional import cross_entropy


def update(net, opt, scheduler, ids, labels):
    if ids.shape != labels.shape or ids.ndim != 2:
        raise ValueError("expected matching [batch, time]")
    opt.zero_grad(set_to_none=True)
    y = labels[:, 1:].reshape(-1)
    n = int((y != -100).sum())
    if n == 0:
        return 0, None
    scores = net(ids[:, :-1]).flatten(0, 1)
    loss = cross_entropy(scores, y, ignore_index=-100, reduction="sum") / n
    loss.backward()
    opt.step()
    scheduler.step()
    return n, loss.item()
