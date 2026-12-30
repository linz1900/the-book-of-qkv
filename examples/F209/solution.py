from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F


def pretrain(model, x):
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    for _ in range(60):
        view = x.clone()
        view[:, 1] = torch.randn(len(x)) * 2
        loss = F.mse_loss(model(view), x[:, :1])
        opt.zero_grad()
        loss.backward()
        opt.step()


def probe(model, train, test):
    model.eval().requires_grad_(False)
    old = model.weight.clone()
    a, b = model(train), model(test)
    head = nn.Linear(1, 2)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    opt = torch.optim.SGD(head.parameters(), lr=0.2)
    labels = (train[:, 0] > 0).long()
    for _ in range(60):
        opt.zero_grad()
        F.cross_entropy(head(a), labels).backward()
        opt.step()
    pred = head(b).argmax(1)
    return (pred == (test[:, 0] > 0)).float().mean(), old
