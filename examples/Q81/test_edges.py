import math

import pytest
import torch
from solution import apply_rope_bidirectional, prefix_mask


def test_signed_displacement_and_actual_readout():
    q = torch.tensor([0., 1.]).expand(1, 1, 5, 2)
    k = q.flip(-1)
    for first, sign in [(2, -1), (0, 1)]:
        ids = torch.tensor([[0, 1, first, first + 1, first + 2]])
        a, b = apply_rope_bidirectional(q, k, 2, ids, 2)
        score = a[0, 0, 2] @ b[0, 0, 1]
        assert score.item() == pytest.approx(sign * math.sin(1))
    scores = torch.zeros(5, 5).masked_fill(~prefix_mask(5, 2), -torch.inf)
    read = scores.softmax(-1) @ torch.tensor([0., 0., 9., 0., 0.])
    torch.testing.assert_close(read, torch.tensor([0., 0., 3., 2.25, 1.8]))


def test_underflowing_base_at_zero_position():
    x = torch.ones(1, 1, 1, 4)
    with pytest.raises(ValueError, match="theta"):
        apply_rope_bidirectional(x, x, 1, torch.tensor([[0]]), 4, theta=1e-50)
