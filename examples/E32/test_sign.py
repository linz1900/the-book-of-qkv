from math import exp
import torch
import pytest
from solution import distance_penalty_attention, alibi_attention


def test_one_nat_penalty_and_unreadable_future():
    q = torch.ones(1, 4, 6, 1)
    k = torch.zeros_like(q)
    k[..., 5, 0] = 1000.
    for op, ratio in [(distance_penalty_attention, exp(-1)), (alibi_attention, exp(1))]:
        _, w = op(q, k, q, return_scores=True)
        row = w[0, 0, 4]
        assert (row[0] / row[4]).item() == pytest.approx(ratio)
        assert row[5].item() == 0. and row.sum().item() == pytest.approx(1.)
