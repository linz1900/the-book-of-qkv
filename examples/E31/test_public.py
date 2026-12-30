"""
Public Test Cases for RoPE Context Extension Scaling
Linus: "Test what matters - correctness, not cleverness"
"""

import torch
import math
from solution import RoPEWithScaling


def test_backward_compatibility():
    """
    Critical test: short context must match standard RoPE exactly.
    Linus: "Never break userspace - this is non-negotiable"
    """
    print("Test 1: Backward Compatibility")
    print("-" * 50)

    # Standard RoPE computation (reference implementation)
    def standard_rope(x, max_seq_len, base=10000.0):
        batch, heads, seq_len, dim = x.shape
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        t = torch.arange(seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        cos = freqs.cos().unsqueeze(0).unsqueeze(0)
        sin = freqs.sin().unsqueeze(0).unsqueeze(0)
        cos = torch.cat([cos, cos], dim=-1)
        sin = torch.cat([sin, sin], dim=-1)

        def rotate_half(x):
            x1, x2 = x[..., :dim // 2], x[..., dim // 2:]
            return torch.cat((-x2, x1), dim=-1)

        return x * cos + rotate_half(x) * sin

    # Test each strategy
    for strategy in ["linear", "dynamic", "ntk"]:
        rope = RoPEWithScaling(
            dim=64,
            max_seq_len=512,
            base=10000.0,
            scaling_strategy=strategy,
            scaling_factor=4.0,
        )

        x = torch.randn(2, 4, 256, 64)
        out_scaled = rope.apply_rotary_pos_emb(x, seq_len=256)
        out_standard = standard_rope(x, max_seq_len=512)

        # Must be IDENTICAL for short context
        max_diff = (out_scaled - out_standard).abs().max().item()
        match = torch.allclose(out_scaled, out_standard, atol=1e-6)

        assert torch.equal(out_scaled, out_standard)
        print(f"  Strategy: {strategy:8s} | Match: {match} | Max diff: {max_diff:.2e}")

    print()


def test_linear_scaling():
    """
    Linear scaling: θ'_i = θ_i / scaling_factor
    """
    print("Test 2: Linear Scaling Strategy")
    print("-" * 50)

    rope = RoPEWithScaling(
        dim=64,
        max_seq_len=512,
        scaling_strategy="linear",
        scaling_factor=2.0,
    )

    x_short = torch.randn(1, 1, 256, 64)
    x_long = torch.randn(1, 1, 1024, 64)

    out_short = rope.apply_rotary_pos_emb(x_short)
    out_long = rope.apply_rotary_pos_emb(x_long)

    print(f"  Short context (256):  output shape = {out_short.shape}")
    print(f"  Long context (1024):  output shape = {out_long.shape}")
    print(f"  Norm preservation:    ||x|| = {x_long.norm():.4f}, ||RoPE(x)|| = {out_long.norm():.4f}")

    # Verify rotation preserves norm
    norm_diff = abs(x_long.norm().item() - out_long.norm().item())
    torch.testing.assert_close(out_long.norm(dim=-1), x_long.norm(dim=-1))
    print(f"  Norm difference:      {norm_diff:.6f} (should be ~0)")
    print()


def test_dynamic_scaling():
    """
    Dynamic scaling: scale = max(1.0, seq_len / original_max_seq_len)
    """
    print("Test 3: Dynamic Scaling Strategy")
    print("-" * 50)

    rope = RoPEWithScaling(
        dim=128,
        max_seq_len=1024,
        scaling_strategy="dynamic",
        scaling_factor=4.0,
    )

    # Test at different sequence lengths
    seq_lengths = [512, 1024, 2048, 4096]

    for seq_len in seq_lengths:
        x = torch.randn(1, 1, seq_len, 128)
        out = rope.apply_rotary_pos_emb(x)

        expected_scale = max(1.0, seq_len / 1024)
        pos = 12
        angle = torch.tensor(pos / expected_scale)
        expected = x[..., pos, 0] * angle.cos() - x[..., pos, 64] * angle.sin()
        torch.testing.assert_close(out[..., pos, 0], expected)
        print(f"  seq_len = {seq_len:4d} | Expected scale: {expected_scale:.2f} | Output shape: {out.shape}")

    print()


def test_ntk_scaling():
    """
    NTK-aware scaling: base' = base * scaling_factor^(d/(d-2))
    """
    print("Test 4: NTK-Aware Scaling Strategy")
    print("-" * 50)

    rope = RoPEWithScaling(
        dim=64,
        max_seq_len=512,
        scaling_strategy="ntk",
        scaling_factor=4.0,
    )

    # NTK should preserve low frequencies better
    # Verify by checking frequency spectrum
    original_base = 10000.0
    ntk_factor = 4.0 ** (64 / (64 - 2))
    expected_base = original_base * ntk_factor

    print(f"  Original base:     {original_base:.2f}")
    print(f"  NTK factor:        {ntk_factor:.4f}")
    print(f"  Adjusted base:     {expected_base:.2f}")

    x = torch.randn(2, 8, 2048, 64)
    out = rope.apply_rotary_pos_emb(x)

    assert out.shape == x.shape
    torch.testing.assert_close(out.norm(dim=-1), x.norm(dim=-1))
    print(f"  Input shape:       {x.shape}")
    print(f"  Output shape:      {out.shape}")
    print()


def test_edge_cases():
    """
    Test boundary conditions and error handling.
    Linus: "Edge cases are where bugs hide - test them ruthlessly"
    """
    print("Test 5: Edge Cases")
    print("-" * 50)

    # Test 1: Minimum configuration
    rope_min = RoPEWithScaling(dim=2, max_seq_len=1, scaling_factor=1.0)
    x_min = torch.randn(1, 1, 1, 2)
    out_min = rope_min.apply_rotary_pos_emb(x_min)
    assert torch.equal(out_min, x_min)
    print(f"  Minimum config: dim=2, seq_len=1 ✓")

    # Test 2: Large dimensions
    rope_large = RoPEWithScaling(dim=4096, max_seq_len=2048, scaling_factor=2.0)
    x_large = torch.randn(1, 1, 1024, 4096)
    out_large = rope_large.apply_rotary_pos_emb(x_large)
    assert out_large.shape == x_large.shape
    print(f"  Large dimension: dim=4096 ✓")

    # Test 3: Extreme scaling factor
    rope_extreme = RoPEWithScaling(dim=64, max_seq_len=512, scaling_factor=100.0)
    x_extreme = torch.randn(1, 1, 512, 64)
    out_extreme = rope_extreme.apply_rotary_pos_emb(x_extreme)
    assert torch.isfinite(out_extreme).all()
    print(f"  Extreme scaling: factor=100.0 ✓")

    # Test 4: Invalid dim (should raise error)
    try:
        rope_invalid = RoPEWithScaling(dim=63, max_seq_len=512)  # odd dim
        raise AssertionError(f"  Invalid dim check: FAILED (should raise error)")
    except ValueError as e:
        print(f"  Invalid dim check: ✓ (caught error)")

    # Test 5: Exceeding cache length
    rope_exceed = RoPEWithScaling(dim=64, max_seq_len=512, scaling_factor=2.0)
    try:
        x_exceed = torch.randn(1, 1, 2048, 64)  # exceeds 512 * 2
        out_exceed = rope_exceed.apply_rotary_pos_emb(x_exceed)
        raise AssertionError(f"  Cache overflow check: FAILED (should raise error)")
    except ValueError as e:
        print(f"  Cache overflow check: ✓ (caught error)")

    print()


def test_numerical_stability():
    """
    Test numerical stability with extreme sequence lengths.
    """
    print("Test 6: Numerical Stability")
    print("-" * 50)

    rope = RoPEWithScaling(
        dim=128,
        max_seq_len=2048,
        scaling_strategy="ntk",
        scaling_factor=16.0,  # Up to 32k context
    )

    # Test at very long sequence
    x_long = torch.randn(1, 1, 32000, 128)
    out_long = rope.apply_rotary_pos_emb(x_long)

    # Check for NaN or Inf
    has_nan = torch.isnan(out_long).any().item()
    has_inf = torch.isinf(out_long).any().item()

    assert not has_nan and not has_inf
    print(f"  Sequence length: 32000")
    print(f"  Has NaN:         {has_nan} (should be False)")
    print(f"  Has Inf:         {has_inf} (should be False)")
    print(f"  Output range:    [{out_long.min():.4f}, {out_long.max():.4f}]")
    print()


def test_strategy_comparison():
    """
    Compare all three strategies on same input.
    """
    print("Test 7: Strategy Comparison")
    print("-" * 50)

    x = torch.randn(1, 1, 1024, 64)

    results = {}
    for strategy in ["linear", "dynamic", "ntk"]:
        rope = RoPEWithScaling(
            dim=64,
            max_seq_len=512,
            scaling_strategy=strategy,
            scaling_factor=4.0,
        )
        out = rope.apply_rotary_pos_emb(x)
        results[strategy] = out

    assert not torch.equal(results["linear"], results["dynamic"])
    assert not torch.equal(results["dynamic"], results["ntk"])
    # Compare outputs
    print(f"  Input norm:      {x.norm():.4f}")
    for strategy, out in results.items():
        print(f"  {strategy:8s} norm: {out.norm():.4f}")

    # Check they produce different results (they should!)
    linear_dynamic_diff = (results["linear"] - results["dynamic"]).abs().max().item()
    linear_ntk_diff = (results["linear"] - results["ntk"]).abs().max().item()
    dynamic_ntk_diff = (results["dynamic"] - results["ntk"]).abs().max().item()

    print(f"\n  Strategy differences (should be > 0):")
    print(f"    linear vs dynamic: {linear_dynamic_diff:.4f}")
    print(f"    linear vs ntk:     {linear_ntk_diff:.4f}")
    print(f"    dynamic vs ntk:    {dynamic_ntk_diff:.4f}")
    print()


def run_all_tests():
    """Run all test cases."""
    print("=" * 50)
    print("RoPE Context Extension Scaling - Public Tests")
    print("=" * 50)
    print()

    test_backward_compatibility()
    test_linear_scaling()
    test_dynamic_scaling()
    test_ntk_scaling()
    test_edge_cases()
    test_numerical_stability()
    test_strategy_comparison()

    print("=" * 50)
    print("All tests completed!")
    print("=" * 50)


if __name__ == "__main__":
    run_all_tests()
