import torch
from solution import TemperatureSampler


def test_cutoff_reached_and_ties():
    equal = torch.zeros(1, 2)
    for kwargs in [dict(top_p=.5), dict(top_k=1)]:
        assert TemperatureSampler(**kwargs).get_probabilities(equal).tolist() == [[1., 0.]]
    assert TemperatureSampler(top_p=.51).get_probabilities(equal).tolist() == [[.5, .5]]
    x = torch.tensor([[1., 3.]], dtype=torch.float64).log()
    assert TemperatureSampler(top_p=.75).get_probabilities(x).tolist() == [[0., 1.]]
    tail = torch.tensor([[0., -60.]])
    assert TemperatureSampler(top_p=1.).get_probabilities(tail)[0, 1] > 0


def test_top_k_changes_denominator_and_returns_original_ids():
    x = torch.tensor([[1., 6., 3.]]).log()
    assert TemperatureSampler(1., 2, .65, 91).sample(x).item() == 1
    assert TemperatureSampler(1., 2, .65).get_probabilities(x).tolist() == [[0., 1., 0.]]
    torch.testing.assert_close(TemperatureSampler(1., None, .65).get_probabilities(x),
                               torch.tensor([[0., 2/3, 1/3]]))
