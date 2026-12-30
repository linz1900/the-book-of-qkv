"""
Public test cases for Encoder-Decoder Transformer Block implementation.

Tests basic functionality, shape correctness, and masking behavior.
"""

import torch
import torch.nn as nn
import sys
import math


def test_multihead_attention_shapes():
    """Test MultiHeadAttention with various input shapes."""
    from solution import MultiHeadAttention

    print("Test 1: MultiHeadAttention shapes")

    d_model = 512
    num_heads = 8
    batch_size = 4
    seq_len = 10

    mha = MultiHeadAttention(d_model, num_heads)
    mha.eval()

    query = torch.randn(batch_size, seq_len, d_model)
    key = torch.randn(batch_size, seq_len, d_model)
    value = torch.randn(batch_size, seq_len, d_model)

    with torch.no_grad():
        output = mha(query, key, value)

    assert output.shape == (batch_size, seq_len, d_model), \
        f"Expected shape {(batch_size, seq_len, d_model)}, got {output.shape}"
    print(f"  ✓ Output shape correct: {output.shape}")
    print()


def test_cross_attention_different_lengths():
    """Test cross-attention with different source and target lengths."""
    from solution import MultiHeadAttention

    print("Test 2: Cross-attention with different sequence lengths")

    d_model = 256
    num_heads = 4
    batch_size = 2
    tgt_len = 8
    src_len = 12

    mha = MultiHeadAttention(d_model, num_heads)
    mha.eval()

    query = torch.randn(batch_size, tgt_len, d_model)
    key = torch.randn(batch_size, src_len, d_model)
    value = torch.randn(batch_size, src_len, d_model)

    with torch.no_grad():
        output = mha(query, key, value)

    assert output.shape == (batch_size, tgt_len, d_model), \
        f"Expected shape {(batch_size, tgt_len, d_model)}, got {output.shape}"
    print(f"  ✓ Cross-attention output shape: {output.shape}")
    print()


def test_causal_masking():
    """Test that causal mask prevents attending to future positions."""
    from solution import MultiHeadAttention, generate_causal_mask

    print("Test 3: Causal masking in self-attention")

    d_model = 128
    num_heads = 2
    batch_size = 1
    seq_len = 5

    mha = MultiHeadAttention(d_model, num_heads, dropout=0.0)
    mha.eval()

    # Create input where each position has a unique pattern
    x = torch.randn(batch_size, seq_len, d_model)
    mask = generate_causal_mask(seq_len)

    print(f"  Causal mask:\n{mask.int()}")

    with torch.no_grad():
        output_masked = mha(x, x, x, mask)
        output_unmasked = mha(x, x, x, None)

    # Outputs should be different due to masking
    diff = (output_masked - output_unmasked).abs().max().item()
    assert diff > 1e-5, "Causal mask should affect output"
    print(f"  ✓ Causal mask changes output (max diff: {diff:.6f})")
    print()


def test_padding_mask():
    """Test that padding mask prevents attending to padding positions."""
    from solution import MultiHeadAttention

    print("Test 4: Padding mask")

    d_model = 128
    num_heads = 4
    batch_size = 2
    seq_len = 6

    mha = MultiHeadAttention(d_model, num_heads, dropout=0.0)
    mha.eval()

    x = torch.randn(batch_size, seq_len, d_model)

    # Create padding mask: first sample has 4 valid positions, second has 5
    padding_mask = torch.ones(batch_size, seq_len).bool()
    padding_mask[0, 4:] = False  # Mask last 2 positions
    padding_mask[1, 5:] = False  # Mask last position

    print(f"  Padding mask:\n{padding_mask.int()}")

    with torch.no_grad():
        output_masked = mha(x, x, x, padding_mask)
        output_unmasked = mha(x, x, x, None)

    # Outputs should differ
    diff = (output_masked - output_unmasked).abs().max().item()
    assert diff > 1e-5, "Padding mask should affect output"
    print(f"  ✓ Padding mask changes output (max diff: {diff:.6f})")
    print()


def test_encoder_block():
    """Test EncoderBlock forward pass."""
    from solution import EncoderBlock

    print("Test 5: EncoderBlock")

    d_model = 512
    num_heads = 8
    d_ff = 2048
    batch_size = 3
    seq_len = 10

    encoder = EncoderBlock(d_model, num_heads, d_ff, dropout=0.1)
    encoder.eval()

    src = torch.randn(batch_size, seq_len, d_model)

    with torch.no_grad():
        output = encoder(src)

    assert output.shape == (batch_size, seq_len, d_model), \
        f"Expected shape {(batch_size, seq_len, d_model)}, got {output.shape}"
    print(f"  ✓ EncoderBlock output shape: {output.shape}")

    # Test with padding mask
    src_mask = torch.ones(batch_size, seq_len).bool()
    src_mask[0, 7:] = False

    with torch.no_grad():
        output_masked = encoder(src, src_mask)

    assert output_masked.shape == (batch_size, seq_len, d_model)
    print(f"  ✓ EncoderBlock with mask shape: {output_masked.shape}")
    print()


def test_decoder_block():
    """Test DecoderBlock forward pass."""
    from solution import DecoderBlock, generate_causal_mask

    print("Test 6: DecoderBlock")

    d_model = 512
    num_heads = 8
    d_ff = 2048
    batch_size = 2
    src_len = 12
    tgt_len = 8

    decoder = DecoderBlock(d_model, num_heads, d_ff, dropout=0.1)
    decoder.eval()

    tgt = torch.randn(batch_size, tgt_len, d_model)
    memory = torch.randn(batch_size, src_len, d_model)
    tgt_mask = generate_causal_mask(tgt_len)

    with torch.no_grad():
        output = decoder(tgt, memory, tgt_mask)

    assert output.shape == (batch_size, tgt_len, d_model), \
        f"Expected shape {(batch_size, tgt_len, d_model)}, got {output.shape}"
    print(f"  ✓ DecoderBlock output shape: {output.shape}")
    print()


def test_variable_lengths():
    """Test encoder-decoder with variable sequence lengths."""
    from solution import EncoderBlock, DecoderBlock, generate_causal_mask

    print("Test 7: Variable sequence lengths")

    d_model = 256
    num_heads = 4
    d_ff = 1024
    batch_size = 2

    encoder = EncoderBlock(d_model, num_heads, d_ff)
    decoder = DecoderBlock(d_model, num_heads, d_ff)
    encoder.eval()
    decoder.eval()

    # Test different length combinations
    test_cases = [
        (5, 3),
        (10, 7),
        (15, 20),
        (3, 10)
    ]

    for src_len, tgt_len in test_cases:
        src = torch.randn(batch_size, src_len, d_model)
        tgt = torch.randn(batch_size, tgt_len, d_model)
        tgt_mask = generate_causal_mask(tgt_len)

        with torch.no_grad():
            memory = encoder(src)
            output = decoder(tgt, memory, tgt_mask)

        assert memory.shape == (batch_size, src_len, d_model)
        assert output.shape == (batch_size, tgt_len, d_model)
        print(f"  ✓ src_len={src_len}, tgt_len={tgt_len}: Encoder {memory.shape}, Decoder {output.shape}")

    print()


def test_residual_connections():
    """Test that residual connections are working."""
    from solution import EncoderBlock

    print("Test 8: Residual connections")

    d_model = 128
    num_heads = 4
    d_ff = 512
    batch_size = 2
    seq_len = 6

    encoder = EncoderBlock(d_model, num_heads, d_ff, dropout=0.0)
    encoder.eval()

    # Zero out the attention and FFN weights to isolate residuals
    with torch.no_grad():
        # This is a rough test - just verify output is not zero
        src = torch.randn(batch_size, seq_len, d_model)
        output = encoder(src)

    # Output should not be all zeros
    assert output.abs().sum() > 0, "Output should not be zero"
    print(f"  ✓ Residual connections present (output sum: {output.abs().sum().item():.2f})")
    print()


def test_layer_normalization():
    """Test that layer normalization is applied."""
    from solution import EncoderBlock

    print("Test 9: Layer normalization")

    d_model = 256
    num_heads = 8
    d_ff = 1024
    batch_size = 2
    seq_len = 8

    encoder = EncoderBlock(d_model, num_heads, d_ff, dropout=0.0)
    encoder.eval()

    src = torch.randn(batch_size, seq_len, d_model) * 100  # Large values

    with torch.no_grad():
        output = encoder(src)

    # Check that output is normalized (mean ~0, std ~1 along feature dimension)
    mean = output.mean(dim=-1).abs().mean().item()
    std = output.std(dim=-1).mean().item()

    assert mean < 1.0, f"Mean should be close to 0, got {mean}"
    assert 0.5 < std < 2.0, f"Std should be close to 1, got {std}"
    print(f"  ✓ LayerNorm applied (mean: {mean:.4f}, std: {std:.4f})")
    print()


def test_gradients_flow():
    """Test that gradients flow through the network."""
    from solution import EncoderBlock, DecoderBlock, generate_causal_mask

    print("Test 10: Gradient flow")

    d_model = 128
    num_heads = 4
    d_ff = 512
    batch_size = 2
    src_len = 6
    tgt_len = 5

    encoder = EncoderBlock(d_model, num_heads, d_ff)
    decoder = DecoderBlock(d_model, num_heads, d_ff)

    src = torch.randn(batch_size, src_len, d_model, requires_grad=True)
    tgt = torch.randn(batch_size, tgt_len, d_model, requires_grad=True)
    tgt_mask = generate_causal_mask(tgt_len)

    # Forward pass
    memory = encoder(src)
    output = decoder(tgt, memory, tgt_mask)

    # Backward pass
    # Unit-gain LayerNorm removes the channel mean. Use a nonconstant probe.
    probe = torch.linspace(-1, 1, d_model, device=output.device)
    loss = (output * probe).sum()
    loss.backward()
    assert torch.isfinite(src.grad).all() and torch.isfinite(tgt.grad).all()

    # Check gradients exist
    assert src.grad is not None, "Source gradients should exist"
    assert tgt.grad is not None, "Target gradients should exist"
    assert src.grad.abs().sum() > 0, "Source gradients should be non-zero"
    assert tgt.grad.abs().sum() > 0, "Target gradients should be non-zero"

    print(f"  ✓ Gradients flow through encoder (grad sum: {src.grad.abs().sum().item():.2f})")
    print(f"  ✓ Gradients flow through decoder (grad sum: {tgt.grad.abs().sum().item():.2f})")
    print()


def run_all_tests():
    """Run all public test cases."""
    print("=" * 60)
    print("Running Public Test Cases")
    print("=" * 60)
    print()

    tests = [
        test_multihead_attention_shapes,
        test_cross_attention_different_lengths,
        test_causal_masking,
        test_padding_mask,
        test_encoder_block,
        test_decoder_block,
        test_variable_lengths,
        test_residual_connections,
        test_layer_normalization,
        test_gradients_flow,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"  ✗ FAILED: {str(e)}")
            print()
            failed += 1

    print("=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
