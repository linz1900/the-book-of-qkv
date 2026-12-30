"""Exercise the acceptance ratio and the mass left after a rejection."""

import math

import pytest
import torch

from solution import speculative_sampling


def fix_draw(monkeypatch, value):
    def draw(*_, **options):
        return torch.tensor([value], dtype=torch.float64, device=options.get("device"))
    monkeypatch.setattr(torch, "rand", draw)


def test_small_draft_probability_is_not_automatic_acceptance(monkeypatch):
    # q(0) ≈ exp(-25), p(0) ≈ exp(-50). The ratio is about 1.39e-11.
    fix_draw(monkeypatch, 0.5)
    q = torch.tensor([[[-25., 0.], [0., 0.]]])
    p = torch.tensor([[[-50., 0.], [0., 0.]]])
    ids, counts = speculative_sampling(q, p, torch.tensor([[0]]), gamma=1)
    assert counts.tolist() == [0]
    assert ids.tolist() == [[1]]


@pytest.mark.parametrize("draw, expected", [(0.4, 1), (0.6, 0)])
def test_ratio_remains_measurable_when_both_probabilities_underflow(
        monkeypatch, draw, expected):
    # Neither probability fits in float64, but their ratio is close to 1/2.
    fix_draw(monkeypatch, draw)
    q = torch.tensor([[[-1000., 0.], [-math.inf, 0.]]], dtype=torch.float64)
    p = q.clone()
    p[0, 0, 0] -= math.log(2)
    ids, counts = speculative_sampling(q, p, torch.tensor([[0]]), gamma=1)
    assert counts.tolist() == [expected]
    assert ids.tolist() == ([[0, 1]] if expected else [[1]])


def test_tiny_positive_residual_keeps_its_own_distribution(monkeypatch):
    # Move 4e-12 of probability from token 0 to 1 and 2 in a ratio of 1:3.
    # A fallback to the original target would incorrectly favor token 3.
    fix_draw(monkeypatch, 0.75)
    q = torch.tensor([[[8e-12, 1e-12, 2e-12, 1.], [1., 1., 1., 1.]]],
                     dtype=torch.float64)
    p = q.clone()
    p[0, 0] = q.new_tensor([4e-12, 2e-12, 5e-12, 1.])

    def check_residual(weights, num_samples):
        assert num_samples == 1
        torch.testing.assert_close(weights, q.new_tensor([0., .25, .75, 0.]),
                                   rtol=1e-9, atol=1e-12)
        return torch.tensor([2])

    monkeypatch.setattr(torch, "multinomial", check_residual)
    ids, counts = speculative_sampling(q.log(), p.log(), torch.tensor([[0]]), 1)
    assert counts.tolist() == [0]
    assert ids.tolist() == [[2]]


def test_mixed_batch_distinguishes_generated_zero_from_padding(monkeypatch):
    fix_draw(monkeypatch, 0.5)
    q = torch.tensor([[[0., 0.], [0., 0.], [0., -math.inf]]]).repeat(2, 1, 1)
    p = q.clone()
    p[0, 0, 1] = -math.inf
    ids, counts = speculative_sampling(q, p, torch.tensor([[1, 1], [0, 1]]), 2)
    assert counts.tolist() == [0, 2]
    assert ids.tolist() == [[0, 0, 0], [0, 1, 0]]
    assert [row[:n + 1].tolist() for row, n in zip(ids, counts)] == [[0], [0, 1, 0]]


def test_impossible_draft_and_invalid_temperature_are_rejected():
    logits = torch.tensor([[[-math.inf, 0.], [0., 0.]]])
    with pytest.raises(ValueError, match="draft"):
        speculative_sampling(logits, logits, torch.tensor([[0]]), 1)
    with pytest.raises(ValueError, match="temperature"):
        speculative_sampling(logits, logits, torch.tensor([[1]]), 1, temperature=0.)
