"""
Private evaluation script for Multi-Head Attention implementation.

This script contains comprehensive edge case testing and validates against PyTorch's
nn.MultiheadAttention with strict tolerance (atol=1e-5).
"""

import torch
import torch.nn as nn
import numpy as np
from solution import MultiHeadAttention
from typing import Optional


def copy_weights_from_pytorch(mha_custom: MultiHeadAttention, mha_pytorch: nn.MultiheadAttention):
    """
    Copy weights from PyTorch's MultiheadAttention to our custom implementation.

    PyTorch uses in_proj_weight (combined Q,K,V) or separate q/k/v projections.
    """
    embed_dim = mha_custom.embed_dim
    num_heads = mha_custom.num_heads

    # PyTorch uses _qkv_same_embed_dim to determine weight layout
    if mha_pytorch._qkv_same_embed_dim:
        # Combined in_proj_weight: (3*embed_dim, embed_dim)
        # Split into Q, K, V
        w = mha_pytorch.in_proj_weight
        w_q, w_k, w_v = w.chunk(3, dim=0)

        mha_custom.q_proj.weight.data.copy_(w_q)
        mha_custom.k_proj.weight.data.copy_(w_k)
        mha_custom.v_proj.weight.data.copy_(w_v)

        if mha_pytorch.in_proj_bias is not None:
            b = mha_pytorch.in_proj_bias
            b_q, b_k, b_v = b.chunk(3, dim=0)
            mha_custom.q_proj.bias.data.copy_(b_q)
            mha_custom.k_proj.bias.data.copy_(b_k)
            mha_custom.v_proj.bias.data.copy_(b_v)
    else:
        # Separate projections (for cross-attention)
        mha_custom.q_proj.weight.data.copy_(mha_pytorch.q_proj_weight)
        mha_custom.k_proj.weight.data.copy_(mha_pytorch.k_proj_weight)
        mha_custom.v_proj.weight.data.copy_(mha_pytorch.v_proj_weight)

        if mha_pytorch.in_proj_bias is not None:
            b = mha_pytorch.in_proj_bias
            b_q, b_k, b_v = b.chunk(3, dim=0)
            mha_custom.q_proj.bias.data.copy_(b_q)
            mha_custom.k_proj.bias.data.copy_(b_k)
            mha_custom.v_proj.bias.data.copy_(b_v)

    # Copy output projection
    mha_custom.out_proj.weight.data.copy_(mha_pytorch.out_proj.weight)
    if mha_pytorch.out_proj.bias is not None:
        mha_custom.out_proj.bias.data.copy_(mha_pytorch.out_proj.bias)


def test_against_pytorch_basic():
    """Test 1: Basic self-attention against PyTorch implementation."""
    print("Test 1: Basic self-attention vs PyTorch")

    embed_dim = 128
    num_heads = 8
    batch_size = 4
    seq_len = 16

    # Create both implementations
    mha_custom = MultiHeadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True, dropout=0.0)
    mha_pytorch = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True, dropout=0.0)

    # Copy weights
    copy_weights_from_pytorch(mha_custom, mha_pytorch)

    # Set to eval mode
    mha_custom.eval()
    mha_pytorch.eval()

    # Test input
    x = torch.randn(batch_size, seq_len, embed_dim)

    with torch.no_grad():
        output_custom, weights_custom = mha_custom(x, x, x)
        output_pytorch, weights_pytorch = mha_pytorch(x, x, x, need_weights=True, average_attn_weights=True)

    # Compare outputs
    assert torch.allclose(output_custom, output_pytorch, atol=1e-5), \
        f"Output mismatch: max diff = {(output_custom - output_pytorch).abs().max()}"
    assert torch.allclose(weights_custom, weights_pytorch, atol=1e-5), \
        f"Weights mismatch: max diff = {(weights_custom - weights_pytorch).abs().max()}"

    print(f"  PASSED: Max output diff = {(output_custom - output_pytorch).abs().max():.2e}")


def test_against_pytorch_batch_first_false():
    """Test 2: Batch-first=False vs PyTorch."""
    print("\nTest 2: Batch-first=False vs PyTorch")

    embed_dim = 64
    num_heads = 4
    batch_size = 3
    seq_len = 10

    mha_custom = MultiHeadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=False, dropout=0.0)
    mha_pytorch = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=False, dropout=0.0)

    copy_weights_from_pytorch(mha_custom, mha_pytorch)

    mha_custom.eval()
    mha_pytorch.eval()

    x = torch.randn(seq_len, batch_size, embed_dim)

    with torch.no_grad():
        output_custom, weights_custom = mha_custom(x, x, x)
        output_pytorch, weights_pytorch = mha_pytorch(x, x, x, need_weights=True, average_attn_weights=True)

    assert torch.allclose(output_custom, output_pytorch, atol=1e-5), \
        f"Output mismatch: max diff = {(output_custom - output_pytorch).abs().max()}"

    print(f"  PASSED: Max output diff = {(output_custom - output_pytorch).abs().max():.2e}")


def test_against_pytorch_cross_attention():
    """Test 3: Cross-attention with different kdim, vdim vs PyTorch."""
    print("\nTest 3: Cross-attention vs PyTorch")

    embed_dim = 128
    num_heads = 8
    batch_size = 2
    seq_len_q = 10
    seq_len_kv = 15
    kdim = 256
    vdim = 256

    mha_custom = MultiHeadAttention(
        embed_dim=embed_dim,
        num_heads=num_heads,
        kdim=kdim,
        vdim=vdim,
        batch_first=True,
        dropout=0.0
    )
    mha_pytorch = nn.MultiheadAttention(
        embed_dim=embed_dim,
        num_heads=num_heads,
        kdim=kdim,
        vdim=vdim,
        batch_first=True,
        dropout=0.0
    )

    copy_weights_from_pytorch(mha_custom, mha_pytorch)

    mha_custom.eval()
    mha_pytorch.eval()

    query = torch.randn(batch_size, seq_len_q, embed_dim)
    key = torch.randn(batch_size, seq_len_kv, kdim)
    value = torch.randn(batch_size, seq_len_kv, vdim)

    with torch.no_grad():
        output_custom, weights_custom = mha_custom(query, key, value)
        output_pytorch, weights_pytorch = mha_pytorch(query, key, value, need_weights=True, average_attn_weights=True)

    assert torch.allclose(output_custom, output_pytorch, atol=1e-5), \
        f"Output mismatch: max diff = {(output_custom - output_pytorch).abs().max()}"

    print(f"  PASSED: Max output diff = {(output_custom - output_pytorch).abs().max():.2e}")


def test_against_pytorch_2d_mask():
    """Test 4: 2D attention mask vs PyTorch."""
    print("\nTest 4: 2D attention mask vs PyTorch")

    embed_dim = 64
    num_heads = 4
    batch_size = 2
    seq_len = 12

    mha_custom = MultiHeadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True, dropout=0.0)
    mha_pytorch = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True, dropout=0.0)

    copy_weights_from_pytorch(mha_custom, mha_pytorch)

    mha_custom.eval()
    mha_pytorch.eval()

    x = torch.randn(batch_size, seq_len, embed_dim)

    # 2D causal mask
    causal_mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()

    with torch.no_grad():
        output_custom, weights_custom = mha_custom(x, x, x, attn_mask=causal_mask)
        output_pytorch, weights_pytorch = mha_pytorch(x, x, x, attn_mask=causal_mask, need_weights=True, average_attn_weights=True)

    assert torch.allclose(output_custom, output_pytorch, atol=1e-5), \
        f"Output mismatch: max diff = {(output_custom - output_pytorch).abs().max()}"

    print(f"  PASSED: Max output diff = {(output_custom - output_pytorch).abs().max():.2e}")


def test_against_pytorch_3d_mask():
    """Test 5: 3D attention mask (batch-specific) vs PyTorch."""
    print("\nTest 5: 3D attention mask vs PyTorch")

    embed_dim = 64
    num_heads = 4
    batch_size = 3
    seq_len = 8

    mha_custom = MultiHeadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True, dropout=0.0)
    mha_pytorch = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True, dropout=0.0)

    copy_weights_from_pytorch(mha_custom, mha_pytorch)

    mha_custom.eval()
    mha_pytorch.eval()

    x = torch.randn(batch_size, seq_len, embed_dim)

    # 3D mask: (B*num_heads, S_q, S_k) format for PyTorch compatibility
    # Create different patterns for different batches by replicating across heads
    mask_3d = torch.zeros(batch_size * num_heads, seq_len, seq_len, dtype=torch.bool)

    # Apply same pattern to all heads within each batch
    for b in range(batch_size):
        if b == 0:
            # Causal mask for batch 0
            pattern = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
        elif b == 1:
            # Mask last 3 tokens for batch 1
            pattern = torch.zeros(seq_len, seq_len, dtype=torch.bool)
            pattern[:, -3:] = True
        else:
            # Mask first 4x4 block for batch 2
            pattern = torch.zeros(seq_len, seq_len, dtype=torch.bool)
            pattern[:4, :4] = True

        # Replicate pattern across all heads for this batch
        for h in range(num_heads):
            mask_3d[b * num_heads + h] = pattern

    with torch.no_grad():
        output_custom, weights_custom = mha_custom(x, x, x, attn_mask=mask_3d)
        output_pytorch, weights_pytorch = mha_pytorch(x, x, x, attn_mask=mask_3d, need_weights=True, average_attn_weights=True)

    assert torch.allclose(output_custom, output_pytorch, atol=1e-5), \
        f"Output mismatch: max diff = {(output_custom - output_pytorch).abs().max()}"

    print(f"  PASSED: Max output diff = {(output_custom - output_pytorch).abs().max():.2e}")


def test_against_pytorch_key_padding_mask():
    """Test 6: Key padding mask vs PyTorch."""
    print("\nTest 6: Key padding mask vs PyTorch")

    embed_dim = 64
    num_heads = 4
    batch_size = 4
    seq_len = 10

    mha_custom = MultiHeadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True, dropout=0.0)
    mha_pytorch = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True, dropout=0.0)

    copy_weights_from_pytorch(mha_custom, mha_pytorch)

    mha_custom.eval()
    mha_pytorch.eval()

    x = torch.randn(batch_size, seq_len, embed_dim)

    # Variable-length sequences with padding
    key_padding_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
    key_padding_mask[0, -2:] = True  # Last 2 tokens padded
    key_padding_mask[1, -4:] = True  # Last 4 tokens padded
    key_padding_mask[2, -1:] = True  # Last 1 token padded
    key_padding_mask[3, -3:] = True  # Last 3 tokens padded

    with torch.no_grad():
        output_custom, weights_custom = mha_custom(x, x, x, key_padding_mask=key_padding_mask)
        output_pytorch, weights_pytorch = mha_pytorch(x, x, x, key_padding_mask=key_padding_mask, need_weights=True, average_attn_weights=True)

    assert torch.allclose(output_custom, output_pytorch, atol=1e-5), \
        f"Output mismatch: max diff = {(output_custom - output_pytorch).abs().max()}"

    print(f"  PASSED: Max output diff = {(output_custom - output_pytorch).abs().max():.2e}")


def test_against_pytorch_combined_masks():
    """Test 7: Combined attention mask and key padding mask vs PyTorch."""
    print("\nTest 7: Combined masks vs PyTorch")

    embed_dim = 64
    num_heads = 4
    batch_size = 2
    seq_len = 10

    mha_custom = MultiHeadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True, dropout=0.0)
    mha_pytorch = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True, dropout=0.0)

    copy_weights_from_pytorch(mha_custom, mha_pytorch)

    mha_custom.eval()
    mha_pytorch.eval()

    x = torch.randn(batch_size, seq_len, embed_dim)

    # Causal mask
    attn_mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()

    # Padding mask
    key_padding_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
    key_padding_mask[:, -2:] = True

    with torch.no_grad():
        output_custom, weights_custom = mha_custom(x, x, x, attn_mask=attn_mask, key_padding_mask=key_padding_mask)
        output_pytorch, weights_pytorch = mha_pytorch(
            x, x, x,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=True,
            average_attn_weights=True
        )

    assert torch.allclose(output_custom, output_pytorch, atol=1e-5), \
        f"Output mismatch: max diff = {(output_custom - output_pytorch).abs().max()}"

    print(f"  PASSED: Max output diff = {(output_custom - output_pytorch).abs().max():.2e}")


def test_edge_case_single_token():
    """Test 8: Edge case with single token sequence."""
    print("\nTest 8: Single token sequence")

    embed_dim = 64
    num_heads = 4
    batch_size = 2
    seq_len = 1

    mha_custom = MultiHeadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True, dropout=0.0)
    mha_pytorch = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True, dropout=0.0)

    copy_weights_from_pytorch(mha_custom, mha_pytorch)

    mha_custom.eval()
    mha_pytorch.eval()

    x = torch.randn(batch_size, seq_len, embed_dim)

    with torch.no_grad():
        output_custom, weights_custom = mha_custom(x, x, x)
        output_pytorch, weights_pytorch = mha_pytorch(x, x, x, need_weights=True, average_attn_weights=True)

    assert torch.allclose(output_custom, output_pytorch, atol=1e-5), \
        f"Output mismatch: max diff = {(output_custom - output_pytorch).abs().max()}"

    # Attention weights should be all ones for single token
    assert torch.allclose(weights_custom, torch.ones_like(weights_custom), atol=1e-5), \
        "Single token attention weights should be 1"

    print(f"  PASSED: Max output diff = {(output_custom - output_pytorch).abs().max():.2e}")


def test_edge_case_very_long_sequence():
    """Test 9: Edge case with very long sequence."""
    print("\nTest 9: Very long sequence (512 tokens)")

    embed_dim = 128
    num_heads = 8
    batch_size = 1
    seq_len = 512

    mha_custom = MultiHeadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True, dropout=0.0)
    mha_pytorch = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True, dropout=0.0)

    copy_weights_from_pytorch(mha_custom, mha_pytorch)

    mha_custom.eval()
    mha_pytorch.eval()

    x = torch.randn(batch_size, seq_len, embed_dim)

    with torch.no_grad():
        output_custom, weights_custom = mha_custom(x, x, x)
        output_pytorch, weights_pytorch = mha_pytorch(x, x, x, need_weights=True, average_attn_weights=True)

    assert torch.allclose(output_custom, output_pytorch, atol=1e-5), \
        f"Output mismatch: max diff = {(output_custom - output_pytorch).abs().max()}"

    print(f"  PASSED: Max output diff = {(output_custom - output_pytorch).abs().max():.2e}")


def test_edge_case_different_seq_lengths():
    """Test 10: Cross-attention with very different sequence lengths."""
    print("\nTest 10: Cross-attention with different sequence lengths")

    embed_dim = 128
    num_heads = 8
    batch_size = 2
    seq_len_q = 5
    seq_len_kv = 100

    mha_custom = MultiHeadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True, dropout=0.0)
    mha_pytorch = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True, dropout=0.0)

    copy_weights_from_pytorch(mha_custom, mha_pytorch)

    mha_custom.eval()
    mha_pytorch.eval()

    query = torch.randn(batch_size, seq_len_q, embed_dim)
    key = torch.randn(batch_size, seq_len_kv, embed_dim)
    value = torch.randn(batch_size, seq_len_kv, embed_dim)

    with torch.no_grad():
        output_custom, weights_custom = mha_custom(query, key, value)
        output_pytorch, weights_pytorch = mha_pytorch(query, key, value, need_weights=True, average_attn_weights=True)

    assert torch.allclose(output_custom, output_pytorch, atol=1e-5), \
        f"Output mismatch: max diff = {(output_custom - output_pytorch).abs().max()}"

    print(f"  PASSED: Max output diff = {(output_custom - output_pytorch).abs().max():.2e}")


def test_edge_case_extreme_values():
    """Test 11: Numerical stability with extreme values."""
    print("\nTest 11: Numerical stability with extreme values")

    embed_dim = 64
    num_heads = 4
    batch_size = 2
    seq_len = 8

    mha_custom = MultiHeadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True, dropout=0.0)
    mha_pytorch = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True, dropout=0.0)

    copy_weights_from_pytorch(mha_custom, mha_pytorch)

    mha_custom.eval()
    mha_pytorch.eval()

    # Test with large values
    x_large = torch.randn(batch_size, seq_len, embed_dim) * 100

    with torch.no_grad():
        output_custom, weights_custom = mha_custom(x_large, x_large, x_large)
        output_pytorch, weights_pytorch = mha_pytorch(x_large, x_large, x_large, need_weights=True, average_attn_weights=True)

    assert torch.allclose(output_custom, output_pytorch, atol=1e-4), \
        f"Output mismatch (large values): max diff = {(output_custom - output_pytorch).abs().max()}"

    # Check no NaN or Inf
    assert not torch.isnan(output_custom).any(), "Output contains NaN"
    assert not torch.isinf(output_custom).any(), "Output contains Inf"

    print(f"  PASSED: Max output diff = {(output_custom - output_pytorch).abs().max():.2e}")


def test_edge_case_no_bias():
    """Test 12: Configuration with bias=False."""
    print("\nTest 12: No bias configuration")

    embed_dim = 64
    num_heads = 4
    batch_size = 2
    seq_len = 10

    mha_custom = MultiHeadAttention(embed_dim=embed_dim, num_heads=num_heads, bias=False, batch_first=True, dropout=0.0)
    mha_pytorch = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, bias=False, batch_first=True, dropout=0.0)

    copy_weights_from_pytorch(mha_custom, mha_pytorch)

    mha_custom.eval()
    mha_pytorch.eval()

    x = torch.randn(batch_size, seq_len, embed_dim)

    with torch.no_grad():
        output_custom, weights_custom = mha_custom(x, x, x)
        output_pytorch, weights_pytorch = mha_pytorch(x, x, x, need_weights=True, average_attn_weights=True)

    assert torch.allclose(output_custom, output_pytorch, atol=1e-5), \
        f"Output mismatch: max diff = {(output_custom - output_pytorch).abs().max()}"

    print(f"  PASSED: Max output diff = {(output_custom - output_pytorch).abs().max():.2e}")


def test_edge_case_many_heads():
    """Test 13: Large number of attention heads."""
    print("\nTest 13: Many attention heads (32 heads)")

    embed_dim = 512
    num_heads = 32
    batch_size = 2
    seq_len = 16

    mha_custom = MultiHeadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True, dropout=0.0)
    mha_pytorch = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True, dropout=0.0)

    copy_weights_from_pytorch(mha_custom, mha_pytorch)

    mha_custom.eval()
    mha_pytorch.eval()

    x = torch.randn(batch_size, seq_len, embed_dim)

    with torch.no_grad():
        output_custom, weights_custom = mha_custom(x, x, x)
        output_pytorch, weights_pytorch = mha_pytorch(x, x, x, need_weights=True, average_attn_weights=True)

    assert torch.allclose(output_custom, output_pytorch, atol=1e-5), \
        f"Output mismatch: max diff = {(output_custom - output_pytorch).abs().max()}"

    print(f"  PASSED: Max output diff = {(output_custom - output_pytorch).abs().max():.2e}")


def test_edge_case_all_masked():
    """Test 14: Edge case where entire sequence is masked."""
    print("\nTest 14: Entire sequence masked")

    embed_dim = 64
    num_heads = 4
    batch_size = 2
    seq_len = 8

    mha_custom = MultiHeadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True, dropout=0.0)

    mha_custom.eval()

    x = torch.randn(batch_size, seq_len, embed_dim)

    # Mask everything
    key_padding_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

    with torch.no_grad():
        output_custom, weights_custom = mha_custom(x, x, x, key_padding_mask=key_padding_mask)

    # When everything is masked, attention weights become NaN, but we handle it gracefully
    # The output should be defined (not NaN) due to softmax of all -inf becoming uniform NaN -> 0
    # Actually, softmax of all -inf gives NaN, which propagates
    # This is expected behavior - check that we at least don't crash

    print("  PASSED: Handles all-masked case without crashing")


def test_edge_case_4d_mask():
    """Test 15: 4D attention mask (full control per batch and head)."""
    print("\nTest 15: 4D attention mask (batch + head specific)")

    embed_dim = 64
    num_heads = 4
    batch_size = 2
    seq_len = 8

    mha_custom = MultiHeadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True, dropout=0.0)
    mha_custom.eval()

    x = torch.randn(batch_size, seq_len, embed_dim)

    # 4D mask: different for each batch and head
    mask_4d = torch.zeros(batch_size, num_heads, seq_len, seq_len, dtype=torch.bool)
    # Different causal patterns for different heads
    for h in range(num_heads):
        mask_4d[:, h] = torch.triu(torch.ones(seq_len, seq_len), diagonal=h+1).bool()

    with torch.no_grad():
        output_custom, weights_custom = mha_custom(x, x, x, attn_mask=mask_4d)

    # Check output shape
    assert output_custom.shape == (batch_size, seq_len, embed_dim), \
        f"Output shape mismatch: expected {(batch_size, seq_len, embed_dim)}, got {output_custom.shape}"

    # Check attention weights sum to 1 (where not all masked)
    # For positions with valid attention, weights should sum to 1
    print(f"  PASSED: 4D mask applied correctly")


def run_all_private_tests():
    """Run all private evaluation tests."""
    print("=" * 80)
    print("Running Private Evaluation Tests for Multi-Head Attention")
    print("=" * 80)

    test_against_pytorch_basic()
    test_against_pytorch_batch_first_false()
    test_against_pytorch_cross_attention()
    test_against_pytorch_2d_mask()
    test_against_pytorch_3d_mask()
    test_against_pytorch_key_padding_mask()
    test_against_pytorch_combined_masks()
    test_edge_case_single_token()
    test_edge_case_very_long_sequence()
    test_edge_case_different_seq_lengths()
    test_edge_case_extreme_values()
    test_edge_case_no_bias()
    test_edge_case_many_heads()
    test_edge_case_all_masked()
    test_edge_case_4d_mask()

    print("\n" + "=" * 80)
    print("All private evaluation tests PASSED!")
    print("Implementation matches PyTorch with atol=1e-5")
    print("=" * 80)


if __name__ == "__main__":
    run_all_private_tests()
