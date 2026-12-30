import math

import pytest
import torch
from solution import MultiQueryAttentionWithRoPE


@pytest.mark.parametrize("groups", [1, 2, 4])
def test_two_visible_keys_check_angle_and_group(groups):
    layer = MultiQueryAttentionWithRoPE(8, 4, groups)
    # The two positions select distinct columns of every projection.
    x = torch.eye(8)[:2].unsqueeze(0)
    with torch.no_grad():
        for p in layer.parameters():
            p.zero_()
        layer.q_proj.weight[::2, 0] = math.sqrt(2)
        layer.k_proj.weight[::2, :2] = 1
        layer.v_proj.weight[::2, 0] = torch.arange(groups)
        layer.v_proj.weight[::2, 1] = torch.arange(groups) + 1
        layer.out_proj.weight.copy_(torch.eye(8))
    y = layer(x, torch.tensor([[0, 1]]))
    base = 1 / (1 + math.exp(1 - math.cos(1)))
    expected = torch.arange(groups).repeat_interleave(4 // groups) + base
    torch.testing.assert_close(y[0, 0, ::2], expected)
    assert not y[0, 0, 1::2].any()
