import torch
from torch import nn
from torch.nn.utils import prune


def update(layer):
    opt = torch.optim.SGD(layer.parameters(), lr=0.01)
    opt.zero_grad()
    layer(torch.ones(1, layer.in_features)).sum().backward()
    opt.step()
    with torch.no_grad():
        layer(torch.ones(1, layer.in_features))  # refresh the masked weight
        return layer.weight.detach().clone()
