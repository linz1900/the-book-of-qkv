import torch
from torch import nn


def inspect(training, record):
    layer = nn.Dropout(p=1.0)
    if training:
        layer.train()
    else:
        layer.eval()
    x = torch.tensor([2.0], requires_grad=True)
    with torch.set_grad_enabled(record):
        y = layer(x) * 3
        if y.requires_grad:
            y.sum().backward()
    return y.item(), None if x.grad is None else x.grad.item()
