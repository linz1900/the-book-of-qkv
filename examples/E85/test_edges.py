import math
import pytest
import torch
from solution import clip_loss


def test_shorter_easier_tail_keeps_per_pair_weight():
    x = torch.tensor([[1.], [1.], [-1.]])
    shards = [(x[:2], x[:2]), (x[2:], x[2:])]
    expected = (2 * math.log(7/3) + math.log(5/3)) / 3
    for size in (1, 2, 3):
        loss = clip_loss(shards, temperature=2 / math.log(3), block=size)
        assert loss.item() == pytest.approx(expected)
