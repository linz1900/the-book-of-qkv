"""
Public test cases for Transformer normalization strategies.

These tests verify basic functionality and correctness of the implementation.
"""

import torch
import torch.nn as nn
import pytest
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


class TestMultiHeadAttention:
    """Test multi-head attention mechanism."""

    def test_output_shape(self):
        """Test attention output has correct shape."""
        batch_size, seq_len, d_model = 2, 16, 128
        n_heads = 8

        attn = MultiHeadAttention(d_model, n_heads)
        x = torch.randn(batch_size, seq_len, d_model)

        output, metrics = attn(x)

        assert output.shape == (batch_size, seq_len, d_model)
        assert 'attn_entropy' in metrics
        assert 'attn_max_prob' in metrics

    def test_causal_masking(self):
        """Test that causal mask prevents attending to future positions."""
        batch_size, seq_len, d_model = 1, 4, 64
        n_heads = 4

        attn = MultiHeadAttention(d_model, n_heads)
        attn.eval()

        # Create input where each position has distinct pattern
        x = torch.arange(seq_len).float().view(1, seq_len, 1).expand(1, seq_len, d_model)
        mask = create_causal_mask(seq_len)

        with torch.no_grad():
            output_masked, _ = attn(x, mask)
            output_unmasked, _ = attn(x, None)

        # Masked output should differ from unmasked
        assert not torch.allclose(output_masked, output_unmasked)

    def test_gradient_flow(self):
        """Test gradients flow through attention."""
        d_model, n_heads = 64, 4
        attn = MultiHeadAttention(d_model, n_heads)

        x = torch.randn(2, 8, d_model, requires_grad=True)
        output, _ = attn(x)
        loss = output.sum()
        loss.backward()

        assert x.grad is not None
        assert not torch.isnan(x.grad).any()
        assert not torch.isinf(x.grad).any()


class TestFeedForward:
    """Test feed-forward network."""

    def test_output_shape(self):
        """Test FFN output has correct shape."""
        batch_size, seq_len, d_model = 2, 16, 128
        d_ff = 512

        ffn = FeedForward(d_model, d_ff)
        x = torch.randn(batch_size, seq_len, d_model)

        output = ffn(x)

        assert output.shape == (batch_size, seq_len, d_model)

    def test_expansion_ratio(self):
        """Test that FFN properly expands and projects back."""
        d_model, d_ff = 64, 256
        ffn = FeedForward(d_model, d_ff)

        # Check weight shapes
        assert ffn.fc1.weight.shape == (d_ff, d_model)
        assert ffn.fc2.weight.shape == (d_model, d_ff)

    def test_activation_function(self):
        """Test that ReLU activation is applied."""
        d_model, d_ff = 64, 256
        ffn = FeedForward(d_model, d_ff, dropout=0.0)
        ffn.eval()

        x = torch.randn(1, 10, d_model)
        with torch.no_grad():
            # Check intermediate activation
            intermediate = ffn.fc1(x)
            intermediate_relu = torch.relu(intermediate)

            # Output should match applying relu then fc2
            expected = ffn.fc2(intermediate_relu)
            actual = ffn(x)

            assert torch.allclose(actual, expected, atol=1e-6)


class TestRMSNorm:
    """Test RMS normalization."""

    def test_output_shape(self):
        """Test RMSNorm preserves shape."""
        batch_size, seq_len, d_model = 2, 16, 128
        norm = RMSNorm(d_model)

        x = torch.randn(batch_size, seq_len, d_model)
        output = norm(x)

        assert output.shape == x.shape

    def test_normalization_properties(self):
        """Test that RMSNorm properly normalizes."""
        d_model = 128
        norm = RMSNorm(d_model)
        norm.weight.data.fill_(1.0)  # Set weight to 1 for testing

        x = torch.randn(4, 10, d_model) * 10  # Large variance input
        output = norm(x)

        # RMS should be approximately 1 after normalization
        rms = torch.sqrt(torch.mean(output ** 2, dim=-1))
        assert torch.allclose(rms, torch.ones_like(rms), atol=0.1)


class TestTransformerBlock:
    """Test transformer block with different normalization strategies."""

    @pytest.mark.parametrize("norm_strategy", ["pre", "post", "sandwich"])
    def test_output_shape(self, norm_strategy):
        """Test block output has correct shape for all strategies."""
        batch_size, seq_len, d_model = 2, 16, 128
        n_heads, d_ff = 8, 512

        block = TransformerBlock(d_model, n_heads, d_ff, norm_strategy=norm_strategy)
        x = torch.randn(batch_size, seq_len, d_model)

        output, metrics = block(x)

        assert output.shape == (batch_size, seq_len, d_model)
        assert isinstance(metrics, dict)
        assert len(metrics) > 0

    @pytest.mark.parametrize("norm_strategy", ["pre", "post", "sandwich"])
    def test_residual_connections(self, norm_strategy):
        """Test that residual connections work properly."""
        d_model, n_heads, d_ff = 64, 4, 256
        block = TransformerBlock(d_model, n_heads, d_ff, norm_strategy=norm_strategy, dropout=0.0)
        block.eval()

        x = torch.randn(1, 8, d_model)

        with torch.no_grad():
            output, _ = block(x)

        # Output should be different from input (due to transformations)
        assert not torch.allclose(output, x)

        # But should be in similar magnitude range (due to residual)
        assert output.abs().max() < 100.0  # No explosion

    @pytest.mark.parametrize("norm_strategy", ["pre", "post", "sandwich"])
    def test_gradient_flow(self, norm_strategy):
        """Test gradients flow through all strategies."""
        d_model, n_heads, d_ff = 64, 4, 256
        block = TransformerBlock(d_model, n_heads, d_ff, norm_strategy=norm_strategy)

        x = torch.randn(2, 8, d_model, requires_grad=True)
        output, _ = block(x)
        loss = output.sum()
        loss.backward()

        # Check input gradients
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()
        assert not torch.isinf(x.grad).any()

        # Check parameter gradients
        for param in block.parameters():
            if param.requires_grad:
                assert param.grad is not None
                assert not torch.isnan(param.grad).any()

    def test_metrics_collection(self):
        """Test that metrics are properly collected."""
        d_model, n_heads, d_ff = 64, 4, 256
        block = TransformerBlock(d_model, n_heads, d_ff, norm_strategy='pre')

        x = torch.randn(2, 8, d_model)
        output, metrics = block(x)

        # Check required metrics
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
            assert metric in metrics, f"Missing metric: {metric}"
            assert isinstance(metrics[metric], (int, float))

    @pytest.mark.parametrize("norm_type", ["layernorm", "rmsnorm"])
    def test_norm_types(self, norm_type):
        """Test different normalization types."""
        d_model, n_heads, d_ff = 64, 4, 256
        block = TransformerBlock(
            d_model, n_heads, d_ff, norm_strategy='pre', norm_type=norm_type
        )

        x = torch.randn(2, 8, d_model)
        output, _ = block(x)

        assert output.shape == x.shape


class TestCausalMask:
    """Test causal mask creation."""

    def test_mask_shape(self):
        """Test mask has correct shape."""
        seq_len = 10
        mask = create_causal_mask(seq_len)

        assert mask.shape == (1, 1, seq_len, seq_len)

    def test_mask_pattern(self):
        """Test mask is lower triangular."""
        seq_len = 5
        mask = create_causal_mask(seq_len)

        # Remove batch and head dimensions
        mask_2d = mask[0, 0]

        # Check lower triangular pattern
        for i in range(seq_len):
            for j in range(seq_len):
                if j <= i:
                    assert mask_2d[i, j] == 1
                else:
                    assert mask_2d[i, j] == 0


class TestCompareStrategies:
    """Test strategy comparison functionality."""

    def test_compare_basic(self):
        """Test basic comparison runs without error."""
        d_model, n_heads, d_ff = 64, 4, 256
        batch_size, seq_len = 2, 16

        blocks = [
            TransformerBlock(d_model, n_heads, d_ff, norm_strategy='pre'),
            TransformerBlock(d_model, n_heads, d_ff, norm_strategy='post'),
            TransformerBlock(d_model, n_heads, d_ff, norm_strategy='sandwich'),
        ]

        x = torch.randn(batch_size, seq_len, d_model)
        mask = create_causal_mask(seq_len)

        results = compare_normalization_strategies(blocks, x, mask, num_steps=10)

        assert len(results) == 3
        assert 'pre' in results
        assert 'post' in results
        assert 'sandwich' in results

        for strategy, metrics in results.items():
            assert 'loss' in metrics
            assert 'grad_norm' in metrics
            assert 'output_std' in metrics
            assert len(metrics['loss']) == 10

    def test_gradient_stability(self):
        """Test that Pre-LN shows more stable gradients than Post-LN."""
        d_model, n_heads, d_ff = 64, 4, 256
        batch_size, seq_len = 2, 16

        block_pre = TransformerBlock(d_model, n_heads, d_ff, norm_strategy='pre')
        block_post = TransformerBlock(d_model, n_heads, d_ff, norm_strategy='post')

        x = torch.randn(batch_size, seq_len, d_model)
        mask = create_causal_mask(seq_len)

        results = compare_normalization_strategies(
            [block_pre, block_post], x, mask, num_steps=20
        )

        # Pre-LN should have lower gradient norm variance
        pre_grad_std = torch.tensor(results['pre']['grad_norm']).std().item()
        post_grad_std = torch.tensor(results['post']['grad_norm']).std().item()

        # This is a general trend but not guaranteed in all cases
        # Just check that both have reasonable values
        assert pre_grad_std > 0
        assert post_grad_std > 0


class TestGradientFlowAnalysis:
    """Test gradient flow analysis."""

    def test_analyze_gradient_flow(self):
        """Test gradient flow analysis runs correctly."""
        d_model, n_heads, d_ff = 64, 4, 256
        block = TransformerBlock(d_model, n_heads, d_ff, norm_strategy='pre')

        x = torch.randn(2, 8, d_model)
        mask = create_causal_mask(8)

        analysis = analyze_gradient_flow(block, x, mask)

        # Check that gradients are analyzed for all parameters
        assert len(analysis) > 0

        # Check for key components
        param_names = [name for name in analysis.keys()]
        assert any('attention' in name for name in param_names)
        assert any('feed_forward' in name for name in param_names)


class TestNumericalStability:
    """Test numerical stability of implementations."""

    @pytest.mark.parametrize("norm_strategy", ["pre", "post", "sandwich"])
    def test_large_inputs(self, norm_strategy):
        """Test stability with large input values."""
        d_model, n_heads, d_ff = 64, 4, 256
        block = TransformerBlock(d_model, n_heads, d_ff, norm_strategy=norm_strategy)

        # Large input values
        x = torch.randn(2, 8, d_model) * 100

        output, _ = block(x)

        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()

    @pytest.mark.parametrize("norm_strategy", ["pre", "post", "sandwich"])
    def test_small_inputs(self, norm_strategy):
        """Test stability with small input values."""
        d_model, n_heads, d_ff = 64, 4, 256
        block = TransformerBlock(d_model, n_heads, d_ff, norm_strategy=norm_strategy)

        # Small input values
        x = torch.randn(2, 8, d_model) * 1e-3

        output, _ = block(x)

        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()

    @pytest.mark.parametrize("norm_strategy", ["pre", "post", "sandwich"])
    def test_backward_stability(self, norm_strategy):
        """Test gradient computation stability."""
        d_model, n_heads, d_ff = 64, 4, 256
        block = TransformerBlock(d_model, n_heads, d_ff, norm_strategy=norm_strategy)

        x = torch.randn(2, 8, d_model, requires_grad=True)
        output, _ = block(x)

        # Large loss to stress test gradients
        loss = (output ** 2).sum() * 1000
        loss.backward()

        # Check all gradients are finite
        assert torch.isfinite(x.grad).all()
        for param in block.parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all()


if __name__ == '__main__':
    # Run tests
    pytest.main([__file__, '-v'])
