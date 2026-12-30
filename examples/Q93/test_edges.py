import math

import pytest
import torch
from solution import token_healing


def test_repair_without_continuation(monkeypatch):
    vocab = {0: " ca", 1: " cat", 2: " Cat", 3: "cat", 4: ""}
    prompt = torch.tensor([[3, 0], [3, 4]])
    scores = torch.tensor([[0., math.log(4), 100., 100., 100.]]).repeat(2, 1)
    draws = []

    def draw(p, num_samples):
        draws.append(p)
        return torch.tensor([1])

    monkeypatch.setattr(torch, "multinomial", draw)
    out = token_healing(prompt, scores, vocab, 0, temperature=2)
    assert out.tolist() == [[3, 1], [3, 4]]
    with pytest.raises(AssertionError):
        token_healing(prompt[:, -1:], scores, vocab, 0)
    assert len(draws) == 1
    torch.testing.assert_close(draws[0], scores.new_tensor([1/3, 2/3, 0, 0, 0]).double())
