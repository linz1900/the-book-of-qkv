import torch
import pytest
from solution import mirostat_step, _bits, _candidates


def test_boundary_precision():
    p = [.5, .25, .125, .125]
    exact_input = torch.tensor([p], dtype=torch.float64).log()
    rounded_input = torch.tensor([p], dtype=torch.float32).log()
    mu = torch.tensor([3.], dtype=torch.float64)
    assert _candidates(_bits(exact_input), mu).tolist() == [[True]*4]
    assert _candidates(_bits(rounded_input), mu).tolist() == [[True, True, False, False]]


def test_two_updates_measure_surprise_before_filtering(monkeypatch):
    x = torch.tensor([[.5, .25, .125, .125]], dtype=torch.float64).log()
    chosen = iter([2, 0])
    def draw(probs, n, generator=None):
        i = next(chosen)
        assert probs[0,i] > 0
        if i == 0:
            assert probs[0,i].item() == pytest.approx(2/3)
        return torch.tensor([[i]])
    monkeypatch.setattr(torch, 'multinomial', draw)
    _, mu = mirostat_step(x, 3., 2., .5)
    assert mu.item() == pytest.approx(2.5)
    _, mu = mirostat_step(x, mu, 2., .5)
    assert mu.item() == pytest.approx(3.)
