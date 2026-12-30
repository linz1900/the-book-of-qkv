import pytest
import torch
from solution import TemperatureSampler


def test_excess_k_still_applies_nucleus():
    scores = torch.tensor([[1., 6., 3.]]).log()
    got = TemperatureSampler(top_k=4, top_p=.65).get_probabilities(scores)
    torch.testing.assert_close(got, torch.tensor([[0., 2/3, 1/3]]))


def test_cold_ties_and_empty_support():
    x = torch.tensor([[1., 1., 0.]])
    cold = TemperatureSampler(.01)
    torch.testing.assert_close(cold.get_probabilities(x), x.new_tensor([[.5, .5, 0.]]))
    with pytest.raises(ValueError):
        cold.sample(torch.cat([x, torch.full_like(x, -torch.inf)]))
    with pytest.raises(ValueError):
        TemperatureSampler(0.)


def test_large_common_offset_does_not_move_the_cutoff():
    sampler = TemperatureSampler(temperature=3, top_p=.65)
    for shift in (0., 16777216.):
        x = torch.tensor([[0., 2.]]) + shift
        assert sampler.get_probabilities(x).tolist() == [[0., 1.]]


def test_ten_equal_weights_stop_at_eight():
    out = TemperatureSampler(top_p=.8).get_probabilities(torch.zeros(1, 10))
    assert out.tolist() == [[.125] * 8 + [0., 0.]]
