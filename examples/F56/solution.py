import torch


def accumulate(targets, size, equal_batches=False):
    if not len(targets) or size < 1:
        raise ValueError("empty window or invalid batch size")
    parts = targets.split(size)
    w = torch.nn.Parameter(targets.new_tensor(0.0))
    opt = torch.optim.SGD([w], lr=0.1)
    opt.zero_grad(set_to_none=True)
    for y in parts:
        losses = (w - y).square() / 2
        if equal_batches:
            loss = losses.mean() / len(parts)
        else:
            loss = losses.sum() / len(targets)
        loss.backward()
    grad = w.grad.item()
    opt.step()
    return grad, w.item()
