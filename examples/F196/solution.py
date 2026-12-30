import copy
import torch
from torch import nn


def run(layers, x, target, cut=False):
    h = x
    for i, layer in enumerate(layers):
        h = layer(h)
        if cut and i == 1:
            h = h.detach()
    (h - target).square().mean().backward()
    return h.detach()


def check(base, x, target, cut):
    shared = copy.deepcopy(base)
    free = [copy.deepcopy(base) for _ in range(3)]
    a = run([shared] * 3, x, target, cut)
    b = run(free, x, target, cut)
    torch.testing.assert_close(a, b)
    parts = [dict(layer.named_parameters()) for layer in free]
    gradients = []
    for name, p in shared.named_parameters():
        gs = [part[name].grad for part in parts]
        assert [g is None for g in gs] == [cut, cut, False]
        torch.testing.assert_close(
            p.grad, sum(g for g in gs if g is not None)
        )
        gradients.append(p.grad.flatten())
    return a, torch.cat(gradients)
