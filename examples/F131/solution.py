import torch
from torch import nn


def audit_step():
    base = nn.Linear(3, 2, bias=False).requires_grad_(False)
    with torch.no_grad():
        base.weight.fill_(1.0)
    a = nn.Parameter(torch.tensor([[1.0, 2.0, 1.0]]))
    b = nn.Parameter(torch.zeros(2, 1))
    opt = torch.optim.SGD([a, b], lr=0.01)
    targets = [id(p) for g in opt.param_groups for p in g["params"]]
    assert sorted(targets) == sorted(map(id, [a, b]))
    old = base.weight.detach().clone()
    old_b = b.detach().clone()
    x = torch.ones(1, 3)
    y = base(x) + (x @ a.T) @ b.T
    y.square().mean().backward()
    assert base.weight.grad is None
    opt.step()
    return (base.weight - old).abs().max().item(), (b - old_b).norm().item()
