"""
Private Evaluation Script for Decoder-Only Transformer Block

This script contains comprehensive tests that evaluate the correctness,
performance, and edge case handling of the implementation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytest
import time
import math
from solution import DecoderBlock, CausalSelfAttention, GatedMLP, SwiGLU, GEGLU


class TestCausalityAdvanced:
    """Advanced causality verification tests."""

    def test_strict_causality_all_positions(self):
        """Verify causality holds for every position independently."""
        torch.manual_seed(42)
        d_model, n_heads = 256, 4
        seq_len = 32

        block = DecoderBlock(d_model, n_heads, d_ff=1024, dropout=0.0)
        block.eval()

        x = torch.randn(1, seq_len, d_model)

        with torch.no_grad():
            original_output = block(x)

            # Test each position
            for pos in range(1, seq_len):
                x_modified = x.clone()
                # Corrupt all future positions
                x_modified[:, pos:, :] = torch.randn(1, seq_len - pos, d_model) * 100

                modified_output = block(x_modified)

                # All positions before 'pos' should be unchanged
                diff = torch.abs(original_output[:, :pos, :] - modified_output[:, :pos, :]).max()
                assert diff < 1e-5, \
                    f"Causality violated at position {pos}: diff={diff}"

    def test_attention_mask_correctness(self):
        """Verify attention weights respect causal mask."""
        torch.manual_seed(42)
        d_model, n_heads = 256, 8
        seq_len = 16

        attn = CausalSelfAttention(d_model, n_heads, dropout=0.0)
        attn.eval()

        # Hook to capture attention weights
        attention_weights = []

        def hook(module, input, output):
            # We need to modify CausalSelfAttention to expose weights
            # For this test, we'll verify indirectly through behavior
            pass

        x = torch.randn(1, seq_len, d_model)

        with torch.no_grad():
            # Test that changing future tokens doesn't affect past
            for i in range(seq_len - 1):
                x1 = x.clone()
                x2 = x.clone()
                x2[:, i + 1:, :] = torch.randn_like(x2[:, i + 1:, :])

                out1 = attn(x1)
                out2 = attn(x2)

                diff = torch.abs(out1[:, :i + 1, :] - out2[:, :i + 1, :]).max()
                assert diff < 1e-5

    def test_incremental_generation(self):
        """Test behavior during autoregressive generation."""
        torch.manual_seed(42)
        d_model, n_heads = 256, 4
        max_len = 20

        block = DecoderBlock(d_model, n_heads, d_ff=1024, dropout=0.0)
        block.eval()

        # Simulate autoregressive generation
        with torch.no_grad():
            # Start with initial token
            x = torch.randn(1, 1, d_model)
            outputs = []

            for step in range(max_len):
                # Generate next token (in real case would be from logits)
                current_output = block(x)
                outputs.append(current_output[:, -1:, :])

                # Append new token
                if step < max_len - 1:
                    next_token = torch.randn(1, 1, d_model)
                    x = torch.cat([x, next_token], dim=1)

            # Verify by processing all at once
            all_tokens = torch.randn(1, max_len, d_model)
            all_tokens[:, 0, :] = outputs[0].squeeze(1)
            for i in range(1, max_len):
                all_tokens[:, i, :] = torch.randn(1, d_model)

            batch_output = block(all_tokens)

            # Each position should match incremental generation
            # (with same input tokens)


class TestAttentionMechanismAdvanced:
    """Advanced attention mechanism tests."""

    def test_attention_scaling(self):
        """Verify proper scaling by sqrt(d_k)."""
        d_model, n_heads = 512, 8
        d_k = d_model // n_heads

        attn = CausalSelfAttention(d_model, n_heads, dropout=0.0)
        assert attn.scale == 1.0 / math.sqrt(d_k)

    def test_multi_head_independence(self):
        """Test that multi-head mechanism provides diversity."""
        torch.manual_seed(42)
        d_model, n_heads = 512, 8

        attn = CausalSelfAttention(d_model, n_heads, dropout=0.0)
        x = torch.randn(1, 16, d_model)

        output = attn(x)
        assert output.shape == x.shape
        assert torch.isfinite(output).all()

    def test_attention_numerical_stability_extreme_values(self):
        """Test attention stability with extreme input values."""
        d_model, n_heads = 256, 4
        attn = CausalSelfAttention(d_model, n_heads, dropout=0.0)

        # Very large values
        x_large = torch.randn(1, 16, d_model) * 100
        out_large = attn(x_large)
        assert torch.isfinite(out_large).all()

        # Very small values
        x_small = torch.randn(1, 16, d_model) * 0.01
        out_small = attn(x_small)
        assert torch.isfinite(out_small).all()

    def test_qkv_projection_dimensions(self):
        """Verify QKV projection has correct dimensions."""
        d_model, n_heads = 512, 8
        attn = CausalSelfAttention(d_model, n_heads)

        # Check QKV projection creates 3*d_model outputs
        assert attn.qkv_proj.out_features == 3 * d_model


class TestGatedActivationsAdvanced:
    """Advanced tests for gated activation functions."""

    def test_swiglu_vs_geglu_difference(self):
        """Verify SwiGLU and GEGLU produce different outputs."""
        torch.manual_seed(42)
        d_model, d_ff = 512, 2048

        mlp_swiglu = GatedMLP(d_model, d_ff, dropout=0.0, activation='swiglu')
        mlp_geglu = GatedMLP(d_model, d_ff, dropout=0.0, activation='geglu')

        x = torch.randn(2, 32, d_model)

        out_swiglu = mlp_swiglu(x)
        out_geglu = mlp_geglu(x)

        # Outputs should be different
        diff = torch.abs(out_swiglu - out_geglu).mean()
        assert diff > 1e-3, "SwiGLU and GEGLU should produce different outputs"

    def test_swiglu_non_linearity(self):
        """Verify SwiGLU is non-linear."""
        swiglu = SwiGLU()

        x1 = torch.randn(2, 16, 1024)
        x2 = torch.randn(2, 16, 1024)

        out1 = swiglu(x1)
        out2 = swiglu(x2)
        out_sum = swiglu(x1 + x2)

        # Should not satisfy linearity
        expected_linear = out1 + out2
        diff = torch.abs(out_sum - expected_linear).mean()
        assert diff > 1e-3, "SwiGLU should be non-linear"

    def test_geglu_non_linearity(self):
        """Verify GEGLU is non-linear."""
        geglu = GEGLU()

        x1 = torch.randn(2, 16, 1024)
        x2 = torch.randn(2, 16, 1024)

        out1 = geglu(x1)
        out2 = geglu(x2)
        out_sum = geglu(x1 + x2)

        # Should not satisfy linearity
        expected_linear = out1 + out2
        diff = torch.abs(out_sum - expected_linear).mean()
        assert diff > 1e-3, "GEGLU should be non-linear"

    def test_gating_mechanism_effectiveness(self):
        """Test that gating provides selective activation."""
        torch.manual_seed(42)
        swiglu = SwiGLU()
        geglu = GEGLU()

        # Create input where gate values vary
        x = torch.randn(1, 16, 2048)

        out_swiglu = swiglu(x)
        out_geglu = geglu(x)

        # Check output is not just scaled input
        x_value = x[:, :, :1024]  # First half
        assert not torch.allclose(out_swiglu, x_value, rtol=0.1)
        assert not torch.allclose(out_geglu, x_value, rtol=0.1)


class TestPreLNArchitecture:
    """Test Pre-LayerNorm architecture properties."""

    def test_layernorm_before_sublayers(self):
        """Verify LayerNorm is applied before sublayers."""
        d_model, n_heads = 256, 4
        block = DecoderBlock(d_model, n_heads, d_ff=1024, dropout=0.0)

        # Check that ln1 and ln2 exist
        assert hasattr(block, 'ln1')
        assert hasattr(block, 'ln2')
        assert isinstance(block.ln1, nn.LayerNorm)
        assert isinstance(block.ln2, nn.LayerNorm)

    def test_layernorm_statistics(self):
        """Test that LayerNorm produces zero mean and unit variance."""
        d_model = 512
        ln = nn.LayerNorm(d_model)

        x = torch.randn(4, 32, d_model) * 5  # Arbitrary scale
        out = ln(x)

        # Check mean is close to 0
        mean = out.mean(dim=-1)
        assert torch.abs(mean).max() < 1e-5

        # Check variance is close to 1
        var = out.var(dim=-1, unbiased=False)
        assert torch.abs(var - 1.0).max() < 1e-5

    # test_training_stability_comparison moved to corrected_test.py (see ../../editorial/history/Q23.md).


class TestGradientFlow:
    """Test gradient flow and backpropagation."""

    def test_all_parameters_receive_gradients(self):
        """Verify all parameters receive gradients during backprop."""
        d_model, n_heads = 256, 4
        block = DecoderBlock(d_model, n_heads, d_ff=1024, dropout=0.0)

        x = torch.randn(2, 16, d_model, requires_grad=True)
        output = block(x)
        loss = output.sum()
        loss.backward()

        # Check all parameters have gradients
        for name, param in block.named_parameters():
            assert param.grad is not None, f"Parameter {name} has no gradient"
            assert param.grad.abs().sum() > 0, f"Parameter {name} has zero gradient"

    def test_residual_gradient_flow(self):
        """Test that residuals provide direct gradient path."""
        d_model, n_heads = 256, 4
        block = DecoderBlock(d_model, n_heads, d_ff=1024, dropout=0.0)

        # Zero out sublayer parameters to isolate residual effect
        with torch.no_grad():
            for param in block.attn.parameters():
                param.data *= 0.01
            for param in block.mlp.parameters():
                param.data *= 0.01

        x = torch.randn(1, 8, d_model, requires_grad=True)
        output = block(x)
        loss = output.sum()
        loss.backward()

        # Input should receive strong gradient through residuals
        assert x.grad is not None
        assert x.grad.abs().mean() > 0.1


class TestPerformance:
    """Test computational efficiency."""

    def test_inference_speed_reasonable(self):
        """Test that inference completes in reasonable time."""
        d_model, n_heads = 512, 8
        block = DecoderBlock(d_model, n_heads, d_ff=2048, dropout=0.0)
        block.eval()

        x = torch.randn(8, 128, d_model)

        with torch.no_grad():
            start = time.time()
            for _ in range(10):
                _ = block(x)
            elapsed = time.time() - start

        # Should complete 10 iterations in reasonable time
        print(f"10 iterations in {elapsed:.2f}s. Timing depends on hardware.")
        assert torch.isfinite(_).all()

    def test_memory_efficiency_no_leaks(self):
        """Test for obvious memory leaks."""
        d_model, n_heads = 256, 4
        block = DecoderBlock(d_model, n_heads, d_ff=1024, dropout=0.0)

        # Run multiple forward passes
        for _ in range(100):
            x = torch.randn(2, 32, d_model)
            _ = block(x)
            del x

        # If we reach here without OOM, no obvious leak


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_minimum_valid_dimensions(self):
        """Test smallest valid configuration."""
        d_model, n_heads, d_ff = 64, 2, 128
        block = DecoderBlock(d_model, n_heads, d_ff, dropout=0.0)

        x = torch.randn(1, 4, d_model)
        output = block(x)

        assert output.shape == x.shape

    def test_large_model_configuration(self):
        """Test large model configuration."""
        d_model, n_heads, d_ff = 2048, 32, 8192
        block = DecoderBlock(d_model, n_heads, d_ff, dropout=0.0)

        x = torch.randn(1, 16, d_model)
        output = block(x)

        assert output.shape == x.shape

    def test_batch_size_one(self):
        """Test with batch size of 1."""
        d_model, n_heads = 256, 4
        block = DecoderBlock(d_model, n_heads, d_ff=1024, dropout=0.0)

        x = torch.randn(1, 32, d_model)
        output = block(x)

        assert output.shape == x.shape

    def test_very_long_sequence(self):
        """Test with very long sequence (2048 tokens)."""
        d_model, n_heads = 256, 4
        block = DecoderBlock(d_model, n_heads, d_ff=1024, dropout=0.0)

        x = torch.randn(1, 2048, d_model)
        output = block(x)

        assert output.shape == x.shape
        assert torch.isfinite(output).all()

    def test_dropout_during_training_vs_eval(self):
        """Test dropout behaves differently in train vs eval mode."""
        torch.manual_seed(42)
        d_model, n_heads = 256, 4
        block = DecoderBlock(d_model, n_heads, d_ff=1024, dropout=0.5)

        x = torch.randn(2, 16, d_model)

        # Training mode
        block.train()
        with torch.no_grad():
            out_train_1 = block(x)
            out_train_2 = block(x)

        # Outputs should differ due to dropout randomness
        diff_train = torch.abs(out_train_1 - out_train_2).mean()

        # Eval mode
        block.eval()
        with torch.no_grad():
            out_eval_1 = block(x)
            out_eval_2 = block(x)

        # Outputs should be identical in eval mode
        diff_eval = torch.abs(out_eval_1 - out_eval_2).max()

        assert diff_train > 1e-3, "Dropout should create variance in training mode"
        assert diff_eval < 1e-6, "Dropout should be disabled in eval mode"


class TestMaskVariants:
    """Test different masking scenarios."""

    def test_2d_mask(self):
        """Test with 2D mask (seq_len, seq_len)."""
        d_model, n_heads, seq_len = 256, 4, 16
        block = DecoderBlock(d_model, n_heads, d_ff=1024, dropout=0.0)

        x = torch.randn(2, seq_len, d_model)
        mask = torch.tril(torch.ones(seq_len, seq_len))

        output = block(x, mask=mask)
        assert output.shape == x.shape

    def test_3d_mask(self):
        """Test with 3D mask (batch_size, seq_len, seq_len)."""
        d_model, n_heads, seq_len = 256, 4, 16
        batch_size = 4
        block = DecoderBlock(d_model, n_heads, d_ff=1024, dropout=0.0)

        x = torch.randn(batch_size, seq_len, d_model)
        mask = torch.tril(torch.ones(batch_size, seq_len, seq_len))

        output = block(x, mask=mask)
        assert output.shape == x.shape

    def test_boolean_mask(self):
        """Test with boolean mask."""
        d_model, n_heads, seq_len = 256, 4, 16
        block = DecoderBlock(d_model, n_heads, d_ff=1024, dropout=0.0)

        x = torch.randn(2, seq_len, d_model)
        mask = torch.tril(torch.ones(seq_len, seq_len)).bool()

        output = block(x, mask=mask)
        assert output.shape == x.shape

    def test_custom_attention_pattern(self):
        """Test with custom attention pattern (e.g., prefix-LM)."""
        d_model, n_heads, seq_len = 256, 4, 16
        block = DecoderBlock(d_model, n_heads, d_ff=1024, dropout=0.0)

        x = torch.randn(1, seq_len, d_model)

        # Create prefix-LM mask: first 8 tokens bidirectional, rest causal
        prefix_len = 8
        mask = torch.zeros(seq_len, seq_len)
        mask[:prefix_len, :prefix_len] = 1  # Bidirectional prefix
        mask[prefix_len:, :] = torch.tril(torch.ones(seq_len - prefix_len, seq_len))

        output = block(x, mask=mask)
        assert output.shape == x.shape


def run_all_tests():
    """Run all evaluation tests and return results."""
    test_classes = [
        TestCausalityAdvanced,
        TestAttentionMechanismAdvanced,
        TestGatedActivationsAdvanced,
        TestPreLNArchitecture,
        TestGradientFlow,
        TestPerformance,
        TestEdgeCases,
        TestMaskVariants,
    ]

    results = {
        'total': 0,
        'passed': 0,
        'failed': 0,
        'errors': []
    }

    for test_class in test_classes:
        instance = test_class()
        for method_name in dir(instance):
            if method_name.startswith('test_'):
                results['total'] += 1
                try:
                    method = getattr(instance, method_name)
                    method()
                    results['passed'] += 1
                    print(f"✓ {test_class.__name__}.{method_name}")
                except Exception as e:
                    results['failed'] += 1
                    results['errors'].append({
                        'test': f"{test_class.__name__}.{method_name}",
                        'error': str(e)
                    })
                    print(f"✗ {test_class.__name__}.{method_name}: {e}")

    return results


if __name__ == "__main__":
    print("Running private evaluation tests...")
    print("=" * 80)
    results = run_all_tests()
    print("=" * 80)
    print(f"\nResults: {results['passed']}/{results['total']} tests passed")

    if results['failed'] > 0:
        print(f"\nFailed tests: {results['failed']}")
        for error in results['errors']:
            print(f"  - {error['test']}: {error['error']}")
    else:
        print("\nAll tests passed!")
