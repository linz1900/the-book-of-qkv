import math
import pytest
import torch
from solution import RoPEWithScaling


@pytest.mark.parametrize("method", ["linear", "ntk", "dynamic"])
def test_scale_matches_independent_complex_rotation(method):
    rope = RoPEWithScaling(4, 4, scaling_strategy=method, scaling_factor=4)
    # Reuse the same instance in both directions across the window boundary.
    for length in (4, 6, 8, 16, 8, 5, 3, 0):
        x = torch.randn(1, 2, length, 4, requires_grad=True)
        y = rope.apply_rotary_pos_emb(x)
        scale, base = 1., 10000.
        if length > 4:
            if method == "ntk":
                base *= 16
            else:
                scale = length / 4 if method == "dynamic" else 4.
        pos = torch.arange(length, dtype=torch.float64)[:, None]
        theta = pos * torch.tensor([1., 1. / math.sqrt(base)]) / scale
        expected = torch.complex(x[..., :2], x[..., 2:]) * torch.exp(1j * theta)
        torch.testing.assert_close(y, torch.cat([expected.real, expected.imag], -1).float())
        y.square().sum().backward()
        torch.testing.assert_close(x.grad, 2 * x)


def test_review_counterexample():
    x = torch.zeros(1, 1, 8, 4)
    x[..., 0] = 1
    rope = RoPEWithScaling(4, 4, scaling_strategy="dynamic", scaling_factor=4)
    assert rope.apply_rotary_pos_emb(x)[0, 0, 4, 0].item() == pytest.approx(math.cos(2))


def test_upper_bound_and_long_run():
    r = RoPEWithScaling(4, 1000, scaling_strategy="dynamic", scaling_factor=100)
    assert torch.isfinite(r.apply_rotary_pos_emb(torch.ones(1, 1, 100000, 4))).all()
    for x, n in [(torch.ones(1, 1, 2, 4), 1), (torch.ones(1, 1, 1, 6), 1),
                 (torch.ones(1, 1, 100001, 4), None)]:
        with pytest.raises(ValueError):
            r.apply_rotary_pos_emb(x, n)
    with pytest.raises(ValueError):
        RoPEWithScaling(2, 4, scaling_strategy="ntk")


def test_fractional_capacity():
    rope = RoPEWithScaling(4, 100, scaling_factor=1.15)
    assert rope.max_cached_seq_len == 115
    x = torch.zeros(1, 1, 115, 4)
    assert rope.apply_rotary_pos_emb(x).shape == x.shape
    with pytest.raises(ValueError):
        rope.apply_rotary_pos_emb(torch.zeros(1, 1, 116, 4))
    assert RoPEWithScaling(4, 3, scaling_factor=1.15).max_cached_seq_len == 3
