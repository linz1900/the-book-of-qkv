import torch


def first_steps(both_zero=False):
    g = torch.Generator().manual_seed(5)
    a = torch.randn(2, 3, generator=g) * (0.0 if both_zero else 0.1)
    a.requires_grad_()
    b = torch.zeros(1, 2, requires_grad=True)
    x = torch.tensor([1.0, 2.0, -1.0])
    base = torch.tensor([3.0])
    history = []
    for _ in range(2):
        pred = base + b @ (a @ x)
        da, db = torch.autograd.grad((pred - 1).square().sum(), (a, b))
        history.append((pred.item(), da.norm().item(), db.norm().item()))
        with torch.no_grad():
            a -= 0.1 * da
            b -= 0.1 * db
    return history
