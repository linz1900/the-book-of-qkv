import torch
from torch import nn
from solution import CheckpointedModel

def test_tied_layer_called_twice():
    m = nn.Linear(1, 1, bias=False)
    nn.init.constant_(m.weight, 2.)
    model = nn.Sequential(m, m)
    for enabled in (False, True):
        m.zero_grad()
        x = torch.ones((1, 1), requires_grad=True)
        y = CheckpointedModel(model, enabled, 2).forward(x)
        y.backward()
        assert y.item() == x.grad.item() == m.weight.grad.item() == 4.
