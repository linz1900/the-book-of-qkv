"""Focused counterparts of upstream tests whose conditions were inconsistent."""
import torch
import pytest
from solution import *


# Adapted from eval_script_private.py
def test_gradient_magnitude_bounds():
    """Test that gradients remain within reasonable bounds"""
    batch, num_heads, seq_len, head_dim = 2, 4, 8, 64
    q = torch.randn(batch, num_heads, seq_len, head_dim, dtype=torch.float16, requires_grad=True)
    k = torch.randn(batch, num_heads, seq_len, head_dim, dtype=torch.float16, requires_grad=True)

    position_ids = torch.randint(100000, 100008, (batch, seq_len))

    q_rot, k_rot = stable_apply_rotary_pos_emb(q, k, position_ids, head_dim)
    loss = q_rot.float().square().sum()+k_rot.float().square().sum()
    loss.backward()

    # Gradient magnitude should be < 1e4 (from spec)
    assert q.grad.abs().max() < 1e4
    assert k.grad.abs().max() < 1e4
    # A constant zero gradient also meets the upper bound. A rotation
    # preserves squared length, so its input gradient should be 2*x.
    for z in (q, k):
        torch.testing.assert_close(z.grad, 2*z, rtol=0.002, atol=0.002)


# Adapted from eval_script_private.py
def test_gradient_flow_extreme_positions():
    """Test gradient flow with extreme positions"""
    batch, num_heads, seq_len, head_dim = 1, 2, 4, 32
    q = torch.randn(batch, num_heads, seq_len, head_dim, dtype=torch.float32, requires_grad=True)
    k = torch.randn(batch, num_heads, seq_len, head_dim, dtype=torch.float32, requires_grad=True)

    position_ids = torch.tensor([[130000, 130001, 130002, 130003]])

    q_rot, k_rot = stable_apply_rotary_pos_emb(q, k, position_ids, head_dim, max_position=131072)
    loss = q_rot.sum()+k_rot.sum()
    loss.backward()

    assert torch.isfinite(q.grad).all()
    assert torch.isfinite(k.grad).all()
    for z in (q, k):
        # Rotating a vector of ones backwards preserves its norm.
        torch.testing.assert_close(z.grad.square().sum(-1),
                                   torch.full_like(z[..., 0], head_dim))


# Adapted from test_case_public.py
def test_gradient_computation_fp16():
    """Test that gradients are computed in fp16"""
    batch, num_heads, seq_len, head_dim = 2, 4, 8, 64
    q = torch.randn(batch, num_heads, seq_len, head_dim, dtype=torch.float16, requires_grad=True)
    k = torch.randn(batch, num_heads, seq_len, head_dim, dtype=torch.float16, requires_grad=True)

    position_ids = torch.randint(1000, 1008, (batch, seq_len))

    q_rot, k_rot = stable_apply_rotary_pos_emb(q, k, position_ids, head_dim)
    loss = q_rot.float().square().sum()+k_rot.float().square().sum()
    loss.backward()

    assert q.grad is not None
    assert k.grad is not None
    for z in (q, k):
        assert z.grad.dtype == torch.float16
        assert torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0


# Adapted from eval_script_private.py
def test_fp16_error_threshold():
    """Compare identical rounded inputs on the output grid."""
    batch, num_heads, seq_len, head_dim = 2, 4, 16, 128

    torch.manual_seed(42)
    q_fp32 = torch.randn(batch, num_heads, seq_len, head_dim, dtype=torch.float32)
    k_fp32 = torch.randn(batch, num_heads, seq_len, head_dim, dtype=torch.float32)
    q_fp16 = q_fp32.half()
    k_fp16 = k_fp32.half()

    position_ids = torch.randint(10000, 10016, (batch, seq_len))

    # Independent reference in double precision, with the same FP16 inputs.
    freq = 10000.0 ** (-torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
    phase = position_ids[:, None, :, None] * freq
    outputs = stable_apply_rotary_pos_emb(
        q_fp16, k_fp16, position_ids, head_dim, use_fp16_safe=True
    )
    for x, actual in zip((q_fp16, k_fp16), outputs):
        a, b = x.double().chunk(2, dim=-1)
        expected = torch.cat([a * phase.cos() - b * phase.sin(),
                              b * phase.cos() + a * phase.sin()], dim=-1)
        assert actual.dtype == torch.float16 and torch.isfinite(actual).all()
        # At a power of two, the steps above and below can differ.
        direction = torch.where(expected > actual, torch.inf, -torch.inf)
        neighbor = torch.nextafter(actual, direction.to(actual.dtype))
        half_step = (neighbor.double() - actual.double()).abs() / 2
        error = (actual.double() - expected).abs()
        assert (error <= half_step + 1e-6).all()
        # Keep the requested threshold where the FP16 spacing permits it.
        assert (error[half_step <= 0.00099] < 0.001).all()
