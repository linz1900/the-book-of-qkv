import torch
from torch.nn.functional import linear


def fuse(w1, b1, w2, b2):
    return w2 @ w1, w2 @ b1 + b2


x = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
a = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
b = torch.tensor([1.0, 2.0])
c = torch.tensor([[2.0, -1.0]])
d = torch.tensor([3.0])
y = linear(linear(x, a, b), c, d).flatten()
