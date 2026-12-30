"""
Private evaluation script for Transformer normalization strategies.

This script tests advanced functionality, edge cases, and production requirements
that go beyond the public test cases.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pytest
from typing import Dict, List
import math

from solution import (
    TransformerBlock,
    MultiHeadAttention,
    FeedForward,
    RMSNorm,
    create_causal_mask,
    compare_normalization_strategies,
    analyze_gradient_flow,
)


class TestAdvancedNormalizationBehavior:
    """Test advanced normalization behavior and edge cases."""

    def test_pre_ln_gradient_magnitude(self):
        """Test that Pre-LN maintains stable gradient magnitudes."""
        d_model, n_heads, d_ff = 128, 8, 512
        depth = 6  # Simulate deep network

        x = torch.randn(2, 16, d_model, requires_grad=True)
        mask = create_causal_mask(16)

        # Stack multiple Pre-LN blocks
        blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, norm_strategy='pre')
            for _ in range(depth)
        ])

        # Forward pass
        h = x
        for block in blocks:
            h, _ = block(h, mask)

        loss = h.sum()
        loss.backward()

        # Gradient should not vanish or explode
        input_grad_norm = x.grad.norm().item()
        assert 1e-5 < input_grad_norm < 1e5, f"Gradient norm {input_grad_norm} out of range"

    def test_post_ln_requires_warmup(self):
        """Test that Post-LN benefits from learning rate warmup."""
        d_model, n_heads, d_ff = 64, 4, 256
        block_post = TransformerBlock(d_model, n_heads, d_ff, norm_strategy='post')

        x = torch.randn(2, 16, d_model)
        mask = create_causal_mask(16)

        optimizer = torch.optim.Adam(block_post.parameters(), lr=1e-3)

        # Train for a few steps
        losses = []
        for step in range(20):
            optimizer.zero_grad()
            output, _ = block_post(x, mask)
            loss = F.mse_loss(output, torch.zeros_like(output))
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        # Loss should generally decrease
        assert losses[-1] < losses[0] * 1.5  # Allow some variance

    def test_sandwich_ln_overhead(self):
        """Test that Sandwich-LN has acceptable computational overhead."""
        d_model, n_heads, d_ff = 128, 8, 512
        batch_size, seq_len = 4, 64

        block_pre = TransformerBlock(d_model, n_heads, d_ff, norm_strategy='pre')
        block_sandwich = TransformerBlock(d_model, n_heads, d_ff, norm_strategy='sandwich')

        x = torch.randn(batch_size, seq_len, d_model)
        mask = create_causal_mask(seq_len)

        # Count parameters
        params_pre = sum(p.numel() for p in block_pre.parameters())
        params_sandwich = sum(p.numel() for p in block_sandwich.parameters())

        # Sandwich-LN should have exactly 2x normalization parameters
        # but same attention and FFN parameters
        diff = params_sandwich - params_pre
        expected_diff = 2 * d_model * 2  # 2 extra LayerNorms, each with d_model params

        assert abs(diff - expected_diff) < 10  # Allow small tolerance

    def test_normalization_position_impact(self):
        """Test that normalization position significantly impacts training."""
        d_model, n_heads, d_ff = 64, 4, 256
        batch_size, seq_len = 2, 16

        blocks = [
            TransformerBlock(d_model, n_heads, d_ff, norm_strategy='pre'),
            TransformerBlock(d_model, n_heads, d_ff, norm_strategy='post'),
            TransformerBlock(d_model, n_heads, d_ff, norm_strategy='sandwich'),
        ]

        x = torch.randn(batch_size, seq_len, d_model)
        mask = create_causal_mask(seq_len)

        results = compare_normalization_strategies(blocks, x, mask, num_steps=50)

        # Extract gradient norm statistics
        pre_grad_norms = results['pre']['grad_norm']
        post_grad_norms = results['post']['grad_norm']
        sandwich_grad_norms = results['sandwich']['grad_norm']

        # Pre-LN and Sandwich should have more stable gradients (lower variance)
        pre_variance = np.var(pre_grad_norms)
        post_variance = np.var(post_grad_norms)
        sandwich_variance = np.var(sandwich_grad_norms)

        # Sandwich should be most stable
        assert sandwich_variance <= max(pre_variance, post_variance) * 1.5


class TestMixedPrecisionCompatibility:
    """Test compatibility with mixed precision training."""

    @pytest.mark.parametrize("norm_strategy", ["pre", "post", "sandwich"])
    def test_fp16_forward(self, norm_strategy):
        """Test forward pass in fp16."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        d_model, n_heads, d_ff = 128, 8, 512
        block = TransformerBlock(d_model, n_heads, d_ff, norm_strategy=norm_strategy)
        block = block.cuda().half()

        x = torch.randn(2, 16, d_model, device='cuda', dtype=torch.float16)
        mask = create_causal_mask(16, device='cuda')

        with torch.cuda.amp.autocast():
            output, metrics = block(x, mask)

        assert output.dtype == torch.float16
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()

    @pytest.mark.parametrize("norm_strategy", ["pre", "post", "sandwich"])
    def test_bfloat16_forward(self, norm_strategy):
        """Test forward pass in bfloat16."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        d_model, n_heads, d_ff = 128, 8, 512
        block = TransformerBlock(d_model, n_heads, d_ff, norm_strategy=norm_strategy)
        block = block.cuda().to(torch.bfloat16)

        x = torch.randn(2, 16, d_model, device='cuda', dtype=torch.bfloat16)
        mask = create_causal_mask(16, device='cuda')

        output, metrics = block(x, mask)

        assert output.dtype == torch.bfloat16
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()


class TestGradientCheckpointing:
    """Test gradient checkpointing compatibility."""

    @pytest.mark.parametrize("norm_strategy", ["pre", "post", "sandwich"])
    def test_checkpoint_compatibility(self, norm_strategy):
        """Test that blocks work with gradient checkpointing."""
        from torch.utils.checkpoint import checkpoint

        d_model, n_heads, d_ff = 64, 4, 256
        block = TransformerBlock(d_model, n_heads, d_ff, norm_strategy=norm_strategy)

        x = torch.randn(2, 16, d_model, requires_grad=True)
        mask = create_causal_mask(16)

        # Forward with checkpointing
        def forward_fn(x):
            output, _ = block(x, mask)
            return output

        output = checkpoint(forward_fn, x)
        loss = output.sum()
        loss.backward()

        assert x.grad is not None
        assert not torch.isnan(x.grad).any()


class TestExtremeBatchSizes:
    """Test behavior with extreme batch sizes."""

    @pytest.mark.parametrize("norm_strategy", ["pre", "post", "sandwich"])
    def test_batch_size_one(self, norm_strategy):
        """Test with batch size 1."""
        d_model, n_heads, d_ff = 64, 4, 256
        block = TransformerBlock(d_model, n_heads, d_ff, norm_strategy=norm_strategy)

        x = torch.randn(1, 16, d_model)
        mask = create_causal_mask(16)

        output, metrics = block(x, mask)

        assert output.shape == (1, 16, d_model)
        assert not torch.isnan(output).any()

    @pytest.mark.parametrize("norm_strategy", ["pre", "post", "sandwich"])
    def test_large_batch_size(self, norm_strategy):
        """Test with large batch size."""
        d_model, n_heads, d_ff = 64, 4, 256
        block = TransformerBlock(d_model, n_heads, d_ff, norm_strategy=norm_strategy)

        x = torch.randn(128, 16, d_model)
        mask = create_causal_mask(16)

        output, metrics = block(x, mask)

        assert output.shape == (128, 16, d_model)
        assert not torch.isnan(output).any()


class TestSequenceLengthVariations:
    """Test behavior with different sequence lengths."""

    @pytest.mark.parametrize("seq_len", [1, 8, 64, 512, 2048])
    @pytest.mark.parametrize("norm_strategy", ["pre", "post"])
    def test_variable_sequence_lengths(self, seq_len, norm_strategy):
        """Test with various sequence lengths."""
        d_model, n_heads, d_ff = 64, 4, 256
        block = TransformerBlock(d_model, n_heads, d_ff, norm_strategy=norm_strategy)

        x = torch.randn(2, seq_len, d_model)
        mask = create_causal_mask(seq_len)

        output, metrics = block(x, mask)

        assert output.shape == (2, seq_len, d_model)
        assert not torch.isnan(output).any()


class TestInitializationStrategies:
    """Test weight initialization strategies."""

    def test_xavier_initialization(self):
        """Test that attention uses Xavier initialization."""
        d_model, n_heads = 128, 8
        attn = MultiHeadAttention(d_model, n_heads)

        # Check that weights are initialized with reasonable variance
        qkv_weight = attn.qkv_proj.weight
        out_weight = attn.out_proj.weight

        # Xavier uniform should give variance ≈ 2/(fan_in + fan_out)
        expected_var_qkv = 2.0 / (d_model + 3 * d_model)
        expected_var_out = 2.0 / (d_model + d_model)

        actual_var_qkv = qkv_weight.var().item()
        actual_var_out = out_weight.var().item()

        # Allow 50% tolerance
        assert abs(actual_var_qkv - expected_var_qkv) < expected_var_qkv * 0.5
        assert abs(actual_var_out - expected_var_out) < expected_var_out * 0.5

    def test_kaiming_initialization(self):
        """Test that FFN uses Kaiming initialization."""
        d_model, d_ff = 128, 512
        ffn = FeedForward(d_model, d_ff)

        # Check that weights are initialized with reasonable variance
        fc1_weight = ffn.fc1.weight

        # Kaiming uniform for ReLU should give variance ≈ 2/fan_in
        expected_var = 2.0 / d_model

        actual_var = fc1_weight.var().item()

        # Allow 50% tolerance
        assert abs(actual_var - expected_var) < expected_var * 0.5

    def test_bias_initialization(self):
        """Test that biases are initialized to zero."""
        d_model, n_heads, d_ff = 64, 4, 256
        block = TransformerBlock(d_model, n_heads, d_ff)

        for name, param in block.named_parameters():
            if 'bias' in name:
                assert torch.allclose(param, torch.zeros_like(param))


class TestRMSNormImplementation:
    """Test RMSNorm implementation details."""

    def test_rmsnorm_vs_layernorm_efficiency(self):
        """Test that RMSNorm is more efficient than LayerNorm."""
        d_model = 512
        batch_size, seq_len = 32, 128

        rms_norm = RMSNorm(d_model)
        layer_norm = nn.LayerNorm(d_model)

        x = torch.randn(batch_size, seq_len, d_model)

        # Count FLOPs (approximate)
        # RMSNorm: mean(x^2), sqrt, division, multiplication
        # LayerNorm: mean(x), variance, sqrt, subtraction, division, multiplication

        # RMSNorm should have fewer parameters (no bias)
        rms_params = sum(p.numel() for p in rms_norm.parameters())
        ln_params = sum(p.numel() for p in layer_norm.parameters())

        assert rms_params < ln_params

    def test_rmsnorm_normalization(self):
        """Test RMSNorm normalization properties."""
        d_model = 128
        norm = RMSNorm(d_model)
        norm.weight.data.fill_(1.0)

        x = torch.randn(4, 10, d_model)
        output = norm(x)

        # Check that RMS is close to 1
        rms = torch.sqrt(torch.mean(output ** 2, dim=-1))
        assert torch.allclose(rms, torch.ones_like(rms), atol=0.15)

    def test_rmsnorm_block_integration(self):
        """Test RMSNorm works correctly in transformer blocks."""
        d_model, n_heads, d_ff = 64, 4, 256
        block_rms = TransformerBlock(
            d_model, n_heads, d_ff, norm_strategy='pre', norm_type='rmsnorm'
        )
        block_ln = TransformerBlock(
            d_model, n_heads, d_ff, norm_strategy='pre', norm_type='layernorm'
        )

        x = torch.randn(2, 16, d_model)
        mask = create_causal_mask(16)

        output_rms, _ = block_rms(x, mask)
        output_ln, _ = block_ln(x, mask)

        # Both should produce valid outputs
        assert not torch.isnan(output_rms).any()
        assert not torch.isnan(output_ln).any()

        # Outputs should be different but similar in magnitude
        assert not torch.allclose(output_rms, output_ln)
        assert torch.abs(output_rms.mean() - output_ln.mean()) < 1.0


class TestAttentionMechanics:
    """Test attention mechanism details."""

    def test_scaled_dot_product(self):
        """Test that attention uses correct scaling factor."""
        d_model, n_heads = 64, 4
        attn = MultiHeadAttention(d_model, n_heads)

        assert attn.d_k == d_model // n_heads

    def test_attention_entropy_range(self):
        """Test that attention entropy is in valid range."""
        d_model, n_heads = 64, 4
        attn = MultiHeadAttention(d_model, n_heads)

        x = torch.randn(2, 16, d_model)
        _, metrics = attn(x)

        # Entropy should be non-negative
        assert metrics['attn_entropy'] >= 0

        # Maximum entropy for sequence length 16
        max_entropy = math.log(16)
        assert metrics['attn_entropy'] <= max_entropy

    def test_attention_dropout(self):
        """Test that dropout is applied to attention weights."""
        d_model, n_heads = 64, 4
        attn_with_dropout = MultiHeadAttention(d_model, n_heads, dropout=0.5)
        attn_without_dropout = MultiHeadAttention(d_model, n_heads, dropout=0.0)

        attn_with_dropout.train()
        attn_without_dropout.eval()

        x = torch.randn(2, 16, d_model)

        # Run multiple times to account for randomness
        outputs_with = []
        outputs_without = []

        for _ in range(5):
            out1, _ = attn_with_dropout(x)
            out2, _ = attn_without_dropout(x)
            outputs_with.append(out1)
            outputs_without.append(out2)

        # With dropout, outputs should vary
        variance_with = torch.stack(outputs_with).var(dim=0).mean().item()

        # Without dropout, outputs should be identical
        variance_without = torch.stack(outputs_without).var(dim=0).mean().item()

        assert variance_with > variance_without


class TestMetricsQuality:
    """Test quality and usefulness of collected metrics."""

    def test_metrics_completeness(self):
        """Test that all expected metrics are collected."""
        d_model, n_heads, d_ff = 64, 4, 256
        block = TransformerBlock(d_model, n_heads, d_ff, norm_strategy='pre')

        x = torch.randn(2, 16, d_model)
        _, metrics = block(x)

        required_metrics = [
            'attn_entropy',
            'attn_max_prob',
            'residual_norm_after_attn',
            'residual_norm_after_ff',
            'output_mean',
            'output_std',
            'output_max',
        ]

        for metric in required_metrics:
            assert metric in metrics
            assert isinstance(metrics[metric], (int, float))
            assert not math.isnan(metrics[metric])

    def test_gradient_statistics_registration(self):
        """Test that gradient hooks are properly registered."""
        d_model, n_heads, d_ff = 64, 4, 256
        block = TransformerBlock(d_model, n_heads, d_ff, norm_strategy='pre')
        block.register_gradient_hooks()

        x = torch.randn(2, 16, d_model, requires_grad=True)
        output, _ = block(x)
        loss = output.sum()
        loss.backward()

        # Gradient statistics should be populated
        assert len(block.gradient_stats) > 0


class TestProductionReadiness:
    """Test production-ready features."""

    @pytest.mark.parametrize("norm_strategy", ["pre", "post", "sandwich"])
    def test_deterministic_forward(self, norm_strategy):
        """Test that forward pass is deterministic when dropout is disabled."""
        torch.manual_seed(42)
        d_model, n_heads, d_ff = 64, 4, 256
        block = TransformerBlock(d_model, n_heads, d_ff, norm_strategy=norm_strategy, dropout=0.0)
        block.eval()

        x = torch.randn(2, 16, d_model)
        mask = create_causal_mask(16)

        with torch.no_grad():
            output1, _ = block(x, mask)
            output2, _ = block(x, mask)

        assert torch.allclose(output1, output2, atol=1e-6)

    @pytest.mark.parametrize("norm_strategy", ["pre", "post", "sandwich"])
    def test_state_dict_save_load(self, norm_strategy):
        """Test that model state can be saved and loaded."""
        d_model, n_heads, d_ff = 64, 4, 256
        block1 = TransformerBlock(d_model, n_heads, d_ff, norm_strategy=norm_strategy)
        block2 = TransformerBlock(d_model, n_heads, d_ff, norm_strategy=norm_strategy)

        x = torch.randn(2, 16, d_model)
        mask = create_causal_mask(16)

        # Save state
        state = block1.state_dict()

        # Load state
        block2.load_state_dict(state)

        # Outputs should match
        block1.eval()
        block2.eval()

        with torch.no_grad():
            output1, _ = block1(x, mask)
            output2, _ = block2(x, mask)

        assert torch.allclose(output1, output2, atol=1e-6)


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_invalid_norm_strategy(self):
        """Test that invalid norm strategy raises error."""
        with pytest.raises(AssertionError):
            TransformerBlock(64, 4, 256, norm_strategy='invalid')

    def test_invalid_norm_type(self):
        """Test that invalid norm type raises error."""
        with pytest.raises(ValueError):
            TransformerBlock(64, 4, 256, norm_type='invalid')

    def test_mismatched_d_model_n_heads(self):
        """Test that d_model must be divisible by n_heads."""
        with pytest.raises(AssertionError):
            MultiHeadAttention(d_model=65, n_heads=8)  # 65 not divisible by 8

    def test_empty_sequence(self):
        """Test behavior with sequence length 0."""
        d_model, n_heads, d_ff = 64, 4, 256
        block = TransformerBlock(d_model, n_heads, d_ff)

        # Empty sequence should still work
        x = torch.randn(2, 0, d_model)

        output, metrics = block(x)
        assert output.shape == (2, 0, d_model)


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])
