"""
Public test cases for Multi-Head Attention implementation.

These tests cover basic functionality that candidates should verify during development.
"""

import torch
import torch.nn as nn
from solution import MultiHeadAttention


def test_basic_self_attention():
    """Test basic self-attention with batch_first=True."""
    print("Test 1: Basic self-attention")

    embed_dim = 64
    num_heads = 4
    batch_size = 2
    seq_len = 10

    mha = MultiHeadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
    x = torch.randn(batch_size, seq_len, embed_dim)

    output, weights = mha(x, x, x)

    assert output.shape == (batch_size, seq_len, embed_dim), f"Expected shape {(batch_size, seq_len, embed_dim)}, got {output.shape}"
    assert weights.shape == (batch_size, seq_len, seq_len), f"Expected weights shape {(batch_size, seq_len, seq_len)}, got {weights.shape}"

    # Check attention weights sum to 1
    assert torch.allclose(weights.sum(dim=-1), torch.ones(batch_size, seq_len), atol=1e-5), "Attention weights should sum to 1"

    print("  PASSED: Output shape and attention weights correct")


def test_batch_first_false():
    """Test with batch_first=False (sequence first layout)."""
    print("\nTest 2: Batch first = False")

    embed_dim = 32
    num_heads = 2
    batch_size = 3
    seq_len = 5

    mha = MultiHeadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=False)
    x = torch.randn(seq_len, batch_size, embed_dim)

    output, weights = mha(x, x, x)

    assert output.shape == (seq_len, batch_size, embed_dim), f"Expected shape {(seq_len, batch_size, embed_dim)}, got {output.shape}"
    assert weights.shape == (batch_size, seq_len, seq_len), f"Expected weights shape {(batch_size, seq_len, seq_len)}, got {weights.shape}"

    print("  PASSED: Batch-first=False layout works correctly")


def test_cross_attention():
    """Test cross-attention with different Q and K,V sources."""
    print("\nTest 3: Cross-attention")

    embed_dim = 128
    num_heads = 8
    batch_size = 4
    seq_len_q = 10
    seq_len_kv = 15
    kdim = 256
    vdim = 256

    mha = MultiHeadAttention(
        embed_dim=embed_dim,
        num_heads=num_heads,
        kdim=kdim,
        vdim=vdim,
        batch_first=True
    )

    query = torch.randn(batch_size, seq_len_q, embed_dim)
    key = torch.randn(batch_size, seq_len_kv, kdim)
    value = torch.randn(batch_size, seq_len_kv, vdim)

    output, weights = mha(query, key, value)

    assert output.shape == (batch_size, seq_len_q, embed_dim), f"Expected shape {(batch_size, seq_len_q, embed_dim)}, got {output.shape}"
    assert weights.shape == (batch_size, seq_len_q, seq_len_kv), f"Expected weights shape {(batch_size, seq_len_q, seq_len_kv)}, got {weights.shape}"

    print("  PASSED: Cross-attention with different dimensions works")


def test_causal_mask():
    """Test with causal (upper triangular) mask."""
    print("\nTest 4: Causal mask")

    embed_dim = 64
    num_heads = 4
    batch_size = 2
    seq_len = 8

    mha = MultiHeadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
    x = torch.randn(batch_size, seq_len, embed_dim)

    # Create causal mask (upper triangular)
    causal_mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()

    output, weights = mha(x, x, x, attn_mask=causal_mask)

    assert output.shape == (batch_size, seq_len, embed_dim), f"Expected shape {(batch_size, seq_len, embed_dim)}, got {output.shape}"

    # Check that attention weights are zero in masked positions
    for b in range(batch_size):
        for i in range(seq_len):
            for j in range(i + 1, seq_len):
                assert weights[b, i, j] < 1e-6, f"Causal mask not applied correctly at position ({b}, {i}, {j})"

    print("  PASSED: Causal mask applied correctly")


def test_key_padding_mask():
    """Test with key padding mask."""
    print("\nTest 5: Key padding mask")

    embed_dim = 64
    num_heads = 4
    batch_size = 2
    seq_len = 10

    mha = MultiHeadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
    x = torch.randn(batch_size, seq_len, embed_dim)

    # Create padding mask (mask out last 3 positions in each batch)
    key_padding_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
    key_padding_mask[:, -3:] = True

    output, weights = mha(x, x, x, key_padding_mask=key_padding_mask)

    assert output.shape == (batch_size, seq_len, embed_dim), f"Expected shape {(batch_size, seq_len, embed_dim)}, got {output.shape}"

    # Check that attention weights are near zero for padded positions
    for b in range(batch_size):
        for i in range(seq_len):
            for j in range(seq_len - 3, seq_len):
                assert weights[b, i, j] < 1e-6, f"Padding mask not applied correctly at position ({b}, {i}, {j})"

    print("  PASSED: Key padding mask applied correctly")


def test_single_head():
    """Test with a single attention head."""
    print("\nTest 6: Single head attention")

    embed_dim = 32
    num_heads = 1
    batch_size = 2
    seq_len = 5

    mha = MultiHeadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
    x = torch.randn(batch_size, seq_len, embed_dim)

    output, weights = mha(x, x, x)

    assert output.shape == (batch_size, seq_len, embed_dim), f"Expected shape {(batch_size, seq_len, embed_dim)}, got {output.shape}"
    assert weights.shape == (batch_size, seq_len, seq_len), f"Expected weights shape {(batch_size, seq_len, seq_len)}, got {weights.shape}"

    print("  PASSED: Single head attention works")


def test_batch_size_one():
    """Test with batch size of 1."""
    print("\nTest 7: Batch size = 1")

    embed_dim = 64
    num_heads = 4
    batch_size = 1
    seq_len = 10

    mha = MultiHeadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
    x = torch.randn(batch_size, seq_len, embed_dim)

    output, weights = mha(x, x, x)

    assert output.shape == (batch_size, seq_len, embed_dim), f"Expected shape {(batch_size, seq_len, embed_dim)}, got {output.shape}"
    assert weights.shape == (batch_size, seq_len, seq_len), f"Expected weights shape {(batch_size, seq_len, seq_len)}, got {weights.shape}"

    print("  PASSED: Batch size 1 works correctly")


def test_no_bias():
    """Test with bias=False."""
    print("\nTest 8: No bias in linear layers")

    embed_dim = 64
    num_heads = 4
    batch_size = 2
    seq_len = 10

    mha = MultiHeadAttention(embed_dim=embed_dim, num_heads=num_heads, bias=False, batch_first=True)

    # Verify no bias parameters
    assert mha.q_proj.bias is None, "Q projection should not have bias"
    assert mha.k_proj.bias is None, "K projection should not have bias"
    assert mha.v_proj.bias is None, "V projection should not have bias"
    assert mha.out_proj.bias is None, "Output projection should not have bias"

    x = torch.randn(batch_size, seq_len, embed_dim)
    output, weights = mha(x, x, x)

    assert output.shape == (batch_size, seq_len, embed_dim), f"Expected shape {(batch_size, seq_len, embed_dim)}, got {output.shape}"

    print("  PASSED: No bias configuration works")


def run_all_tests():
    """Run all public test cases."""
    print("=" * 70)
    print("Running Public Test Cases for Multi-Head Attention")
    print("=" * 70)

    test_basic_self_attention()
    test_batch_first_false()
    test_cross_attention()
    test_causal_mask()
    test_key_padding_mask()
    test_single_head()
    test_batch_size_one()
    test_no_bias()

    print("\n" + "=" * 70)
    print("All public tests PASSED!")
    print("=" * 70)


if __name__ == "__main__":
    run_all_tests()
