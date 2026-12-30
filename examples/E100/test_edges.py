import torch
from solution import Resampler


def test_missing_and_real_zero_differ_in_backward():
    m = Resampler(1, 1, 1, rounds=2)
    with torch.no_grad():
        m.latents.fill_(3.)
        for layer in (m.key, m.query, m.value):
            layer.weight.fill_(1.)
    real = torch.zeros(1, 1, requires_grad=True)
    y, present = m([torch.empty(0, 1), real])
    assert y.flatten().tolist() == [3., 3.]
    assert present.tolist() == [False, True]
    grad, = torch.autograd.grad(y.sum(), m.latents, retain_graph=True)
    assert grad.item() == 2.
    y[present].sum().backward()
    assert real.grad.item() == 2. and m.latents.grad.item() == 1.
