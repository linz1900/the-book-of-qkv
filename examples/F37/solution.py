import torch
from torch import nn


def draw(p, n=50000):
    dropout = nn.Dropout(p)
    x = torch.full((n,), 3.0)
    train = dropout(x)
    valid = dropout.eval()(x)
    return train, valid


torch.manual_seed(37)
y, inv = draw(0.25)
