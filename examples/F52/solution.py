import math
import torch


def trial(lr):
    x = torch.tensor([1.0, 3.0], dtype=torch.float64)
    w = torch.nn.Parameter(x.new_tensor(0.0))
    opt = torch.optim.SGD([w], lr=lr)

    def loss():
        return (w * x - 2 * x).square().mean() / 2

    before = loss()
    before.backward()
    opt.step()
    return before.item(), w.item(), loss().item()
