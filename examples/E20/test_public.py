"""
Public test cases for Multi-Query Attention.

These tests verify basic functionality that candidates can debug against.
"""

import torch
import torch.nn as nn
from solution import MultiQueryAttention


def test_initialization():
    """Test 1: Proper initialization with correct dimensions."""
    embed_dim = 128
    num_heads = 8

    mqa = MultiQueryAttention(embed_dim, num_heads)

    # Check head dimension calculation
    assert mqa.head_dim == embed_dim // num_heads, "Incorrect head_dim calculation"

    # Check projection layer shapes
    assert mqa.q_proj.weight.shape == (embed_dim, embed_dim), "Q projection has wrong shape"
    assert mqa.k_proj.weight.shape == (mqa.head_dim, embed_dim), "K projection should be single head"
    assert mqa.v_proj.weight.shape == (mqa.head_dim, embed_dim), "V projection should be single head"

    print("✓ Test 1 passed: Initialization")


def test_invalid_embed_dim():
    """Test 2: Reject embed_dim not divisible by num_heads."""
    try:
        mqa = MultiQueryAttention(embed_dim=100, num_heads=8)
        assert False, "Should raise ValueError for non-divisible embed_dim"
    except ValueError as e:
        assert "divisible" in str(e).lower(), "Error message should mention divisibility"

    print("✓ Test 2 passed: Invalid embed_dim rejection")


def test_forward_shape():
    """Test 3: Output shape matches input shape."""
    batch_size, seq_len, embed_dim = 2, 10, 64
    num_heads = 4

    mqa = MultiQueryAttention(embed_dim, num_heads)
    x = torch.randn(batch_size, seq_len, embed_dim)

    output = mqa(x)

    assert output.shape == (batch_size, seq_len, embed_dim), \
        f"Expected shape {(batch_size, seq_len, embed_dim)}, got {output.shape}"

    print("✓ Test 3 passed: Forward pass shape")


def test_causal_masking():
    """Test 4: Causal mask correctly prevents future attention."""
    batch_size, seq_len, embed_dim = 1, 4, 64
    num_heads = 4

    # Set seed for reproducibility
    torch.manual_seed(42)

    mqa = MultiQueryAttention(embed_dim, num_heads, dropout=0.0)
    mqa.eval()

    # Create input where each position has distinct values
    x = torch.arange(seq_len).float().view(1, seq_len, 1).expand(batch_size, seq_len, embed_dim)

    # Causal mask: upper triangular (future positions masked)
    # mask[i, j] = True means position i cannot attend to position j
    mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)

    output = mqa(x, mask)

    # With causal mask, first position should only attend to itself
    # Output should be deterministic with fixed seed and no dropout
    assert output.shape == (batch_size, seq_len, embed_dim), "Output shape mismatch with mask"

    # Verify mask actually affects output
    output_no_mask = mqa(x, mask=None)
    assert not torch.allclose(output, output_no_mask, atol=1e-6), \
        "Mask should change the output"

    print("✓ Test 4 passed: Causal masking")


def test_mask_broadcasting():
    """Test 5: Mask broadcasts correctly from 3D to 4D."""
    batch_size, seq_len, embed_dim = 2, 5, 32
    num_heads = 4

    mqa = MultiQueryAttention(embed_dim, num_heads)
    x = torch.randn(batch_size, seq_len, embed_dim)

    # Test both 3D and 4D masks
    mask_3d = torch.rand(batch_size, seq_len, seq_len) > 0.5  # (B, L, L)
    mask_4d = mask_3d.unsqueeze(1)  # (B, 1, L, L)

    output_3d = mqa(x, mask_3d)
    output_4d = mqa(x, mask_4d)

    # Both should produce same result (mask broadcasting works)
    assert torch.allclose(output_3d, output_4d, atol=1e-6), \
        "3D and 4D masks should produce identical output"

    print("✓ Test 5 passed: Mask broadcasting")


def test_kv_memory_efficiency():
    """Test 6: Verify K/V projections use less memory than MHA."""
    embed_dim = 256
    num_heads = 16

    mqa = MultiQueryAttention(embed_dim, num_heads)

    # Count K/V projection parameters
    k_params = mqa.k_proj.weight.numel()
    v_params = mqa.v_proj.weight.numel()
    kv_total = k_params + v_params

    # In MHA, K/V would each have embed_dim * embed_dim parameters
    mha_kv_total = 2 * embed_dim * embed_dim

    # MQA should use exactly num_heads times less memory for K/V
    expected_mqa_kv = mha_kv_total // num_heads
    assert kv_total == expected_mqa_kv, \
        f"Expected {expected_mqa_kv} K/V params, got {kv_total}"

    savings = (mha_kv_total - kv_total) / mha_kv_total
    assert savings > 0.5, "Should save >50% on K/V parameters with num_heads=16"

    print(f"✓ Test 6 passed: K/V memory efficiency ({savings*100:.1f}% savings)")


def test_different_sequence_lengths():
    """Test 7: Handle various sequence lengths."""
    embed_dim = 64
    num_heads = 8

    mqa = MultiQueryAttention(embed_dim, num_heads)

    for seq_len in [1, 7, 32, 128]:
        batch_size = 2
        x = torch.randn(batch_size, seq_len, embed_dim)
        output = mqa(x)

        assert output.shape == (batch_size, seq_len, embed_dim), \
            f"Failed for seq_len={seq_len}"

    print("✓ Test 7 passed: Various sequence lengths")


def test_gradient_flow():
    """Test 8: Gradients flow through the network."""
    batch_size, seq_len, embed_dim = 2, 4, 32
    num_heads = 4

    mqa = MultiQueryAttention(embed_dim, num_heads)
    x = torch.randn(batch_size, seq_len, embed_dim, requires_grad=True)

    output = mqa(x)
    loss = output.sum()
    loss.backward()

    # Check gradients exist
    assert x.grad is not None, "Input gradients should exist"
    assert mqa.q_proj.weight.grad is not None, "Q projection gradients should exist"
    assert mqa.k_proj.weight.grad is not None, "K projection gradients should exist"
    assert mqa.v_proj.weight.grad is not None, "V projection gradients should exist"

    # Check gradients are non-zero
    assert torch.abs(x.grad).sum() > 0, "Input gradients should be non-zero"
    assert torch.abs(mqa.k_proj.weight.grad).sum() > 0, "K gradients should be non-zero"

    print("✓ Test 8 passed: Gradient flow")


def test_deterministic_output():
    """Test 9: Same input produces same output (no dropout in eval mode)."""
    batch_size, seq_len, embed_dim = 2, 5, 64
    num_heads = 8

    torch.manual_seed(42)
    mqa = MultiQueryAttention(embed_dim, num_heads, dropout=0.1)
    mqa.eval()

    x = torch.randn(batch_size, seq_len, embed_dim)

    output1 = mqa(x)
    output2 = mqa(x)

    assert torch.allclose(output1, output2, atol=1e-6), \
        "Same input should produce same output in eval mode"

    print("✓ Test 9 passed: Deterministic output")


def test_attention_mask_semantics():
    """Test 10: Verify True in mask means 'masked out' (set to -inf)."""
    batch_size, seq_len, embed_dim = 1, 3, 32
    num_heads = 4

    torch.manual_seed(123)
    mqa = MultiQueryAttention(embed_dim, num_heads, dropout=0.0)
    mqa.eval()

    # Create input where each token is different
    x = torch.randn(batch_size, seq_len, embed_dim)

    # Mask that blocks all attention (all True)
    full_mask = torch.ones(batch_size, seq_len, seq_len, dtype=torch.bool)
    # Diagonal should be False to allow self-attention
    for i in range(seq_len):
        full_mask[0, i, i] = False

    output_masked = mqa(x, full_mask)

    # With only self-attention allowed, output should be function of input only
    # (no information from other positions)
    assert output_masked.shape == (batch_size, seq_len, embed_dim), "Shape mismatch"

    # Create mask where nothing is blocked (all False)
    no_mask = torch.zeros(batch_size, seq_len, seq_len, dtype=torch.bool)
    output_no_mask = mqa(x, no_mask)

    # These should be different (full_mask restricts attention)
    assert not torch.allclose(output_masked, output_no_mask, atol=1e-5), \
        "Full mask should produce different output than no mask"

    print("✓ Test 10 passed: Attention mask semantics")


def run_all_tests():
    """Run all public test cases."""
    print("=" * 60)
    print("Running Public Test Cases for Multi-Query Attention")
    print("=" * 60)

    test_initialization()
    test_invalid_embed_dim()
    test_forward_shape()
    test_causal_masking()
    test_mask_broadcasting()
    test_kv_memory_efficiency()
    test_different_sequence_lengths()
    test_gradient_flow()
    test_deterministic_output()
    test_attention_mask_semantics()

    print("=" * 60)
    print("All 10 public tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
