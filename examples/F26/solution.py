import torch


def inspect(x):
    w = torch.ones(2, 2, requires_grad=True)
    b = torch.tensor([-5.0, 1.0], requires_grad=True)
    z = x @ w.T + b
    z.relu().sum().backward()
    return (z > 0).sum(0), w.grad, b.grad


active, dw, db = inspect(torch.tensor([[1.0, 2.0], [2.0, 2.0]]))
