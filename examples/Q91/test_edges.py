import math

import torch
from solution import speculative_sampling


def test_temperature_changes_acceptance_before_resampling(monkeypatch):
    q = torch.tensor([[[math.log(4), 0.], [0., 0.]]])
    p = torch.tensor([[[0., 0.], [0., -torch.inf]]])
    proposal = torch.tensor([[0]])

    def draw(*args, **kwargs):
        return torch.tensor([.7], **kwargs)

    monkeypatch.setattr(torch, "rand", draw)
    for temp, count, result in [(1., 0, [1]), (2., 1, [0, 0])]:
        ids, n = speculative_sampling(q, p, proposal, 1, temp)
        assert n.tolist() == [count] and ids.tolist() == [result]
