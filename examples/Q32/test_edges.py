import math
import pytest
import torch
from solution import distance_penalty_attention


def test_value_exposes_future_leak():
    q = torch.zeros(1, 8, 2, 1)
    for future in (10., 1e6):
        v = torch.tensor([0., future]).view(1, 1, 2, 1).expand_as(q)
        masked = distance_penalty_attention(q, q, v)
        both = distance_penalty_attention(q, q, v, use_causal_mask=False)
        assert masked[0, 0, 0, 0] == 0
        assert both[0, 0, 0, 0].item() == pytest.approx(future / (1 + math.exp(0.5)))


def test_widen_before_dot():
    x = torch.full((1, 1, 1, 2), 200., dtype=torch.float16)
    y, p = distance_penalty_attention(x, x, x, return_scores=True)
    assert p.item() == 1
    torch.testing.assert_close(y, x)
