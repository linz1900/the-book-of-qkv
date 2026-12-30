import torch


def probe(after_relu):
    x = torch.tensor([-2.0, 3.0], requires_grad=True)
    w = torch.zeros(2, 2, requires_grad=True)
    y = x + w @ x
    if after_relu:
        y = y.relu()
    y.backward(torch.tensor([4.0, 5.0]))
    return y.tolist(), x.grad.tolist(), w.grad


y, dx, dw = probe(False)
