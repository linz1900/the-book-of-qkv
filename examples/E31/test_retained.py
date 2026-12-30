"""Tests adapted for pytest from Q31, eval_script_private.py.
JonnesLin / mle-leetcode · © 2026 MLE-Leetcode Contributors.
https://github.com/JonnesLin/mle-leetcode/tree/490385044b103e4dd599150183e14b05d00c9ab3
CC BY-SA 4.0 · https://creativecommons.org/licenses/by-sa/4.0/
Merged for local use, omitting standalone runners and superseded cases.
Set RUN_LARGE=1 for high-memory or long-running cases.
Test outcomes use assertions instead of returned metrics.
"""

import os
import pytest


# eval_script_private.py
import torch
import math
from solution import RoPEWithScaling


def test_exact_backward_compatibility():
    """
    CRITICAL: Ensure 100% backward compatibility for short contexts.
    Any deviation is a bug.
    """
    print('CRITICAL TEST: Exact Backward Compatibility')
    print('-' * 60)

    class StandardRoPE:

        def __init__(self, dim, max_seq_len, base=10000.0):
            self.dim = dim
            inv_freq = 1.0 / base ** (torch.arange(0, dim, 2).float() / dim)
            t = torch.arange(max_seq_len, dtype=torch.float32)
            freqs = torch.outer(t, inv_freq)
            self.cos_cache = freqs.cos()
            self.sin_cache = freqs.sin()

        def apply(self, x, seq_len):
            cos = self.cos_cache[:seq_len].unsqueeze(0).unsqueeze(0)
            sin = self.sin_cache[:seq_len].unsqueeze(0).unsqueeze(0)
            cos = torch.cat([cos, cos], dim=-1)
            sin = torch.cat([sin, sin], dim=-1)

            def rotate_half(x):
                x1, x2 = (x[..., :self.dim // 2], x[..., self.dim // 2:])
                return torch.cat((-x2, x1), dim=-1)
            return x * cos + rotate_half(x) * sin
    configs = [{'dim': 64, 'max_seq_len': 512, 'test_seq_len': 256, 'scaling_factor': 2.0}, {'dim': 128, 'max_seq_len': 1024, 'test_seq_len': 512, 'scaling_factor': 4.0}, {'dim': 256, 'max_seq_len': 2048, 'test_seq_len': 1024, 'scaling_factor': 8.0}]
    all_passed = True
    for config in configs:
        dim = config['dim']
        max_seq_len = config['max_seq_len']
        test_seq_len = config['test_seq_len']
        scaling_factor = config['scaling_factor']
        x = torch.randn(2, 4, test_seq_len, dim)
        standard_rope = StandardRoPE(dim, max_seq_len)
        expected = standard_rope.apply(x, test_seq_len)
        for strategy in ['linear', 'dynamic', 'ntk']:
            rope = RoPEWithScaling(dim=dim, max_seq_len=max_seq_len, scaling_strategy=strategy, scaling_factor=scaling_factor)
            actual = rope.apply_rotary_pos_emb(x, seq_len=test_seq_len)
            max_diff = (actual - expected).abs().max().item()
            passed = max_diff < 1e-06
            status = '✓ PASS' if passed else '✗ FAIL'
            print(f'  dim={dim:3d}, seq={test_seq_len:4d}, strategy={strategy:8s}: {status} (max_diff={max_diff:.2e})')
            if not passed:
                all_passed = False
    print(f"\nResult: {('ALL PASSED' if all_passed else 'FAILED')}")
    print()
    assert all_passed


def cosine_row(rope, length, position):
    # The first component of a rotated (1, 0) pair is its cosine.
    probe = torch.zeros(1, 1, length, rope.dim)
    probe[..., :rope.dim // 2] = 1
    return rope.apply_rotary_pos_emb(probe)[0, 0, position, :rope.dim // 2]


def test_linear_scaling_formula():
    """
    Verify linear scaling implements correct formula: θ'_i = θ_i / scaling_factor
    Long calls rescale the complete sequence. Test both lengths separately.
    """
    print('TEST: Linear Scaling Formula Verification')
    print('-' * 60)
    dim = 128
    max_seq_len = 1024
    base = 10000.0
    scaling_factor = 4.0
    rope = RoPEWithScaling(dim=dim, max_seq_len=max_seq_len, base=base, scaling_strategy='linear', scaling_factor=scaling_factor)
    expected_inv_freq_short = 1.0 / base ** (torch.arange(0, dim, 2).float() / dim)
    actual_cos_short = cosine_row(rope, max_seq_len, max_seq_len - 1)
    expected_cos_short = torch.cos(expected_inv_freq_short * (max_seq_len - 1))
    max_diff_short = (actual_cos_short - expected_cos_short).abs().max().item()
    expected_inv_freq_long = expected_inv_freq_short / scaling_factor
    long_pos = max_seq_len
    actual_cos_long = cosine_row(rope, long_pos + 1, long_pos)
    expected_cos_long = torch.cos(expected_inv_freq_long * long_pos)
    max_diff_long = (actual_cos_long - expected_cos_long).abs().max().item()
    passed = max_diff_short < 1e-06 and max_diff_long < 1e-06
    print(f'  Short context (pos={max_seq_len - 1}):')
    print(f'    Max difference:       {max_diff_short:.2e} (should be ~0)')
    print(f'  Long context (pos={long_pos}):')
    print(f'    Expected inv_freq[0]: {expected_inv_freq_long[0]:.8f}')
    print(f'    Max difference:       {max_diff_long:.2e} (should be ~0)')
    print(f"  Result: {('✓ PASS' if passed else '✗ FAIL')}")
    print()
    assert passed


def test_dynamic_scaling_adaptivity():
    """
    Verify dynamic scaling adapts based on actual sequence length.
    """
    print('TEST: Dynamic Scaling Adaptivity')
    print('-' * 60)
    dim = 64
    max_seq_len = 512
    scaling_factor = 8.0
    rope = RoPEWithScaling(dim=dim, max_seq_len=max_seq_len, scaling_strategy='dynamic', scaling_factor=scaling_factor)
    x_boundary = torch.randn(1, 1, max_seq_len, dim)
    out_boundary = rope.apply_rotary_pos_emb(x_boundary, seq_len=max_seq_len)
    x_2x = torch.randn(1, 1, max_seq_len * 2, dim)
    out_2x = rope.apply_rotary_pos_emb(x_2x, seq_len=max_seq_len * 2)
    cos_before = cosine_row(rope, max_seq_len, max_seq_len - 1)
    cos_after = cosine_row(rope, max_seq_len * 2, max_seq_len)
    inv_freq = 1 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
    torch.testing.assert_close(cos_after, torch.cos(max_seq_len * inv_freq / 2))
    diff = (cos_after - cos_before).abs().mean().item()
    print(f'  Max seq len:           {max_seq_len}')
    print(f'  cos[{max_seq_len - 1}] mean:     {cos_before.mean():.6f}')
    print(f'  cos[{max_seq_len}] mean:       {cos_after.mean():.6f}')
    print(f'  Transition difference: {diff:.6f} (should be > 0)')
    print(f"  Result: {('✓ PASS' if diff > 1e-06 else '✗ FAIL')}")
    print()
    assert diff > 1e-06


def test_ntk_scaling_formula():
    """
    Verify NTK scaling implements: base' = base * scaling_factor^(d/(d-2))
    Long calls rescale the complete sequence. Test both lengths separately.
    """
    print('TEST: NTK Scaling Formula Verification')
    print('-' * 60)
    dim = 128
    max_seq_len = 1024
    base = 10000.0
    scaling_factor = 4.0
    rope = RoPEWithScaling(dim=dim, max_seq_len=max_seq_len, base=base, scaling_strategy='ntk', scaling_factor=scaling_factor)
    expected_inv_freq_short = 1.0 / base ** (torch.arange(0, dim, 2).float() / dim)
    actual_cos_short = cosine_row(rope, max_seq_len, max_seq_len - 1)
    expected_cos_short = torch.cos(expected_inv_freq_short * (max_seq_len - 1))
    max_diff_short = (actual_cos_short - expected_cos_short).abs().max().item()
    ntk_factor = scaling_factor ** (dim / (dim - 2))
    expected_adjusted_base = base * ntk_factor
    expected_inv_freq_long = 1.0 / expected_adjusted_base ** (torch.arange(0, dim, 2).float() / dim)
    long_pos = max_seq_len
    actual_cos_long = cosine_row(rope, long_pos + 1, long_pos)
    expected_cos_long = torch.cos(expected_inv_freq_long * long_pos)
    max_diff_long = (actual_cos_long - expected_cos_long).abs().max().item()
    passed = max_diff_short < 1e-06 and max_diff_long < 1e-06
    print(f'  NTK factor:           {ntk_factor:.8f}')
    print(f'  Expected adj. base:   {expected_adjusted_base:.2f}')
    print(f'  Short context (pos={max_seq_len - 1}):')
    print(f'    Max difference:       {max_diff_short:.2e} (should be ~0)')
    print(f'  Long context (pos={long_pos}):')
    print(f'    Expected inv_freq[0]: {expected_inv_freq_long[0]:.8f}')
    print(f'    Max difference:       {max_diff_long:.2e} (should be ~0)')
    print(f"  Result: {('✓ PASS' if passed else '✗ FAIL')}")
    print()
    assert passed


def test_extreme_sequence_lengths():
    """
    Test stability with very long sequences (100k tokens).
    """
    print('TEST: Extreme Sequence Lengths')
    print('-' * 60)
    dim = 128
    max_seq_len = 2048
    scaling_factor = 50.0
    rope = RoPEWithScaling(dim=dim, max_seq_len=max_seq_len, scaling_strategy='ntk', scaling_factor=scaling_factor)
    test_seq_len = 100000
    x = torch.randn(1, 1, test_seq_len, dim)
    out = rope.apply_rotary_pos_emb(x, seq_len=test_seq_len)
    has_nan = torch.isnan(out).any().item()
    has_inf = torch.isinf(out).any().item()
    passed = not has_nan and (not has_inf)
    print(f'  Sequence length:  {test_seq_len:,}')
    print(f'  Has NaN:          {has_nan}')
    print(f'  Has Inf:          {has_inf}')
    print(f'  Output min:       {out.min():.4f}')
    print(f'  Output max:       {out.max():.4f}')
    print(f"  Result: {('✓ PASS' if passed else '✗ FAIL')}")
    print()
    assert passed


def test_batch_independence():
    """
    Verify that different batch elements are processed independently.
    """
    print('TEST: Batch Independence')
    print('-' * 60)
    rope = RoPEWithScaling(dim=64, max_seq_len=512, scaling_strategy='linear', scaling_factor=2.0)
    x1 = torch.randn(1, 2, 256, 64)
    x2 = torch.randn(1, 2, 256, 64)
    out1 = rope.apply_rotary_pos_emb(x1)
    out2 = rope.apply_rotary_pos_emb(x2)
    x_combined = torch.cat([x1, x2], dim=0)
    out_combined = rope.apply_rotary_pos_emb(x_combined)
    diff1 = (out_combined[0:1] - out1).abs().max().item()
    diff2 = (out_combined[1:2] - out2).abs().max().item()
    passed = diff1 < 1e-07 and diff2 < 1e-07
    print(f'  Batch 1 difference: {diff1:.2e}')
    print(f'  Batch 2 difference: {diff2:.2e}')
    print(f"  Result: {('✓ PASS' if passed else '✗ FAIL')}")
    print()
    assert passed


def test_error_handling():
    """
    Test proper error handling for invalid inputs.
    """
    print('TEST: Error Handling')
    print('-' * 60)
    test_cases = [('Odd dimension', lambda: RoPEWithScaling(dim=63, max_seq_len=512), ValueError), ('Zero max_seq_len', lambda: RoPEWithScaling(dim=64, max_seq_len=0), ValueError), ('Negative scaling_factor', lambda: RoPEWithScaling(dim=64, max_seq_len=512, scaling_factor=0.5), ValueError), ('Invalid strategy', lambda: RoPEWithScaling(dim=64, max_seq_len=512, scaling_strategy='invalid'), ValueError)]
    all_passed = True
    for name, func, expected_error in test_cases:
        try:
            func()
            print(f'  {name:25s}: ✗ FAIL (should raise {expected_error.__name__})')
            all_passed = False
        except expected_error:
            print(f'  {name:25s}: ✓ PASS (raised {expected_error.__name__})')
        except Exception as e:
            print(f'  {name:25s}: ✗ FAIL (raised {type(e).__name__} instead)')
            all_passed = False
    rope = RoPEWithScaling(dim=64, max_seq_len=512, scaling_factor=2.0)
    try:
        x_exceed = torch.randn(1, 1, 2048, 64)
        rope.apply_rotary_pos_emb(x_exceed)
        print(f"  {'Exceeding cache':25s}: ✗ FAIL (should raise ValueError)")
        all_passed = False
    except ValueError:
        print(f"  {'Exceeding cache':25s}: ✓ PASS (raised ValueError)")
    print(f"\nResult: {('ALL PASSED' if all_passed else 'FAILED')}")
    print()
    assert all_passed


@pytest.mark.skipif(os.getenv('RUN_LARGE') != '1', reason='high memory or long run, set RUN_LARGE=1')
def test_performance_characteristics():
    """
    Verify computational efficiency (no redundant calculations).
    """
    print('TEST: Performance Characteristics')
    print('-' * 60)
    import time
    rope = RoPEWithScaling(dim=256, max_seq_len=2048, scaling_strategy='dynamic', scaling_factor=4.0)
    x_warmup = torch.randn(4, 8, 1024, 256)
    _ = rope.apply_rotary_pos_emb(x_warmup)
    x_bench = torch.randn(4, 8, 4096, 256)
    start = time.perf_counter()
    for _ in range(100):
        out = rope.apply_rotary_pos_emb(x_bench)
    end = time.perf_counter()
    avg_time_ms = (end - start) / 100 * 1000
    print(f'  Input shape:      {x_bench.shape}')
    print(f'  Iterations:       100')
    print(f'  Avg time:         {avg_time_ms:.2f} ms')
    print(f'  Throughput:       {4 * 8 * 4096 / avg_time_ms:.0f}k tokens/sec')
    print()
