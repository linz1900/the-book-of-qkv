import torch
import torch.nn.functional as F


def memorize(x, y, lr=1.0, steps=50):
    seen = {}
    for row, target in zip(x.tolist(), y.tolist()):
        if seen.setdefault(tuple(row), target) != target:
            raise ValueError("conflicting labels")
    w = torch.nn.Parameter(x.new_zeros(x.shape[1], 4))
    opt = torch.optim.SGD([w], lr=lr)
    log = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(x @ w, y)
        loss.backward()
        if w.grad is None or not w.grad.isfinite().all():
            raise RuntimeError("missing or invalid gradient")
        old = w.detach().clone()
        opt.step()
        delta = (w.detach() - old).norm()
        log.append((loss.item(), w.grad.norm().item(), delta.item()))
    return log, (x @ w).argmax(1)
