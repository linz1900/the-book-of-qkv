import torch


def first_step(outgoing):
    w = torch.ones(2, 2, requires_grad=True)
    v = torch.tensor(outgoing, requires_grad=True)
    x = torch.tensor([1.0, 2.0])
    h = (w @ x).relu()
    prediction = v @ h
    loss = 0.5 * (prediction - 1) ** 2
    loss.backward()
    with torch.no_grad():
        w -= 0.01 * w.grad
        v -= 0.01 * v.grad
    return w, v


a, u = first_step([1.0, 1.0])
b, v = first_step([1.0, 2.0])
