import torch
from torch.nn.functional import conv2d


def footprint():
    x = torch.zeros(1, 1, 11, 11, requires_grad=True)
    k = torch.ones(1, 1, 3, 3)
    y = conv2d(conv2d(x, k, stride=2), k)
    (grad,) = torch.autograd.grad(y[0, 0, 1, 1], x)
    return grad[0, 0]
