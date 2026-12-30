import math
import pytest
import torch
from solution import MultiHeadAttention, RMSNorm


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_average_metrics_include_blocked_rows(dtype):
    net = MultiHeadAttention(2, 1, 0.).to(dtype)
    with torch.no_grad():
        net.qkv_proj.weight.copy_(torch.eye(2).repeat(3, 1))
        net.out_proj.weight.copy_(torch.eye(2))
    x = torch.full((1, 2, 2), 300., dtype=dtype)
    y, base = net(x)
    torch.testing.assert_close(y, x)
    assert base["attn_entropy"] == pytest.approx(math.log(2))
    assert base["attn_max_prob"] == .5
    z, partial = net(x, torch.tensor([[1, 1], [0, 0]]))
    torch.testing.assert_close(z[:, 0], x[:, 0])
    assert z[:, 1].count_nonzero() == 0
    assert partial["attn_entropy"] == pytest.approx(math.log(2)/2)
    assert partial["attn_max_prob"] == .25
    torch.testing.assert_close(RMSNorm(2).to(dtype)(x), torch.ones_like(x))


def test_float32_needs_scaling_before_squaring():
    x = torch.full((1, 1, 2), 1e20)
    torch.testing.assert_close(RMSNorm(2)(x), torch.ones_like(x))
