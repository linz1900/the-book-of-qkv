import torch
from torch import nn


def insert_identity(head):
    block = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
    for layer in block:
        nn.init.eye_(layer.weight)
        nn.init.zeros_(layer.bias)
    return nn.Sequential(block, head)


x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 2.0]])
target = torch.tensor([[2.0], [-1.0], [-4.0]])
head = nn.Linear(2, 1, bias=False)
with torch.no_grad():
    head.weight.copy_(torch.linalg.lstsq(x, target).solution.T)
old = head(x).detach()
deeper = insert_identity(head)
