import torch
from torch.nn.functional import layer_norm


def probe(pre, weights):
    x = torch.tensor([1.0, 2.0, 6.0], dtype=torch.float64, requires_grad=True)
    w = torch.zeros(3, 3, dtype=x.dtype)
    if pre:
        y = x + w @ layer_norm(x, (3,))
    else:
        y = layer_norm(x + w @ x, (3,))
    y.backward(torch.tensor(weights, dtype=x.dtype))
    return y.detach(), x.grad


before, dx = probe(True, [1, 1, 1])
after, dz = probe(False, [1, 1, 1])
