"""
Public Test Cases for RMSNorm Implementation

These tests verify basic functionality and correctness of the RMSNorm implementation.
Students can use these to validate their solution before submission.
"""

import torch
import torch.nn as nn
import pytest
import sys
from pathlib import Path

# Add parent directory to path to import solution
sys.path.insert(0, str(Path(__file__).parent))

from solution import RMSNorm, compare_with_layernorm, analyze_difference


class TestRMSNormBasic:
    """Basic functionality tests for RMSNorm."""

    def test_initialization(self):
        """Test RMSNorm initialization with different parameters."""
        # Test with int normalized_shape
        rms_norm = RMSNorm(512)
        assert rms_norm.normalized_shape == (512,)
        assert rms_norm.eps == 1e-6
        assert rms_norm.weight.shape == (512,)

        # Test with tuple normalized_shape
        rms_norm = RMSNorm((256, 128))
        assert rms_norm.normalized_shape == (256, 128)
        assert rms_norm.weight.shape == (256, 128)

        # Test with custom eps
        rms_norm = RMSNorm(128, eps=1e-5)
        assert rms_norm.eps == 1e-5

    def test_weight_initialization(self):
        """Test that weights are initialized to ones."""
        rms_norm = RMSNorm(256)
        assert torch.allclose(rms_norm.weight, torch.ones(256))

    def test_forward_shape_2d(self):
        """Test forward pass with 2D input."""
        batch_size, features = 4, 512
        rms_norm = RMSNorm(features)
        x = torch.randn(batch_size, features)
        output = rms_norm(x)

        assert output.shape == x.shape
        assert output.dtype == x.dtype

    def test_forward_shape_3d(self):
        """Test forward pass with 3D input (typical for transformers)."""
        batch_size, seq_len, hidden_dim = 2, 10, 256
        rms_norm = RMSNorm(hidden_dim)
        x = torch.randn(batch_size, seq_len, hidden_dim)
        output = rms_norm(x)

        assert output.shape == x.shape

    def test_forward_shape_multidim(self):
        """Test forward pass with multi-dimensional normalized_shape."""
        rms_norm = RMSNorm((16, 32))
        x = torch.randn(4, 16, 32)
        output = rms_norm(x)

        assert output.shape == x.shape

    def test_invalid_input_shape(self):
        """Test that invalid input shapes raise ValueError."""
        rms_norm = RMSNorm(512)
        x = torch.randn(4, 256)  # Wrong size

        with pytest.raises(ValueError):
            rms_norm(x)


class TestRMSNormNumerical:
    """Numerical correctness tests for RMSNorm."""

    def test_normalization_simple(self):
        """Test normalization on a simple known input."""
        rms_norm = RMSNorm(4)

        # Simple input: [1, 2, 3, 4]
        x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])

        # Manual calculation:
        # mean(x^2) = (1 + 4 + 9 + 16) / 4 = 30 / 4 = 7.5
        # rms = sqrt(7.5 + 1e-6) ≈ 2.7386
        # normalized = x / rms

        output = rms_norm(x)

        # Verify RMS calculation
        expected_rms = torch.sqrt(torch.mean(x ** 2) + 1e-6)
        expected_output = x / expected_rms

        assert torch.allclose(output, expected_output, atol=1e-5)

    def test_normalization_zero_mean(self):
        """Test RMSNorm with zero-mean input (where it differs from LayerNorm)."""
        rms_norm = RMSNorm(4)

        # Zero-mean input
        x = torch.tensor([[-2.0, -1.0, 1.0, 2.0]])

        output = rms_norm(x)

        # RMS should still normalize even though mean is zero
        rms = torch.sqrt(torch.mean(x ** 2) + 1e-6)
        expected = x / rms

        assert torch.allclose(output, expected, atol=1e-5)

    def test_batch_independence(self):
        """Test that each sample in batch is normalized independently."""
        rms_norm = RMSNorm(4)

        x = torch.tensor([
            [1.0, 2.0, 3.0, 4.0],
            [2.0, 4.0, 6.0, 8.0]
        ])

        output = rms_norm(x)

        # Normalize each row independently
        for i in range(x.shape[0]):
            rms = torch.sqrt(torch.mean(x[i] ** 2) + 1e-6)
            expected = x[i] / rms
            assert torch.allclose(output[i], expected, atol=1e-5)

    def test_numerical_stability_small_values(self):
        """Test numerical stability with very small values."""
        rms_norm = RMSNorm(256)
        x = torch.randn(4, 256) * 1e-8

        output = rms_norm(x)

        # Should not produce NaN or Inf
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()

    def test_numerical_stability_large_values(self):
        """Test numerical stability with very large values."""
        rms_norm = RMSNorm(256)
        x = torch.randn(4, 256) * 1e8

        output = rms_norm(x)

        # Should not produce NaN or Inf
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()


class TestRMSNormGradients:
    """Test gradient computation for RMSNorm."""

    def test_gradient_flow(self):
        """Test that gradients flow through RMSNorm."""
        rms_norm = RMSNorm(128)
        x = torch.randn(4, 128, requires_grad=True)

        output = rms_norm(x)
        loss = output.sum()
        loss.backward()

        # Check that gradients exist
        assert x.grad is not None
        assert rms_norm.weight.grad is not None

        # Check that gradients are not zero
        assert not torch.allclose(x.grad, torch.zeros_like(x.grad))
        assert not torch.allclose(rms_norm.weight.grad, torch.zeros_like(rms_norm.weight.grad))

    def test_gradient_shape(self):
        """Test that gradient shapes match parameter shapes."""
        rms_norm = RMSNorm(256)
        x = torch.randn(2, 10, 256, requires_grad=True)

        output = rms_norm(x)
        loss = output.sum()
        loss.backward()

        assert x.grad.shape == x.shape
        assert rms_norm.weight.grad.shape == rms_norm.weight.shape

    def test_gradient_numerical(self):
        """Test gradient correctness using finite differences."""
        rms_norm = RMSNorm(8)
        x = torch.randn(2, 8, requires_grad=True)

        # Compute analytical gradient
        output = rms_norm(x)
        loss = output.sum()
        loss.backward()
        analytical_grad = x.grad.clone()

        # Compute numerical gradient
        eps = 1e-4
        numerical_grad = torch.zeros_like(x)

        for i in range(x.shape[0]):
            for j in range(x.shape[1]):
                # f(x + eps)
                x_plus = x.detach().clone()
                x_plus[i, j] += eps
                x_plus.requires_grad = True
                output_plus = rms_norm(x_plus).sum()

                # f(x - eps)
                x_minus = x.detach().clone()
                x_minus[i, j] -= eps
                x_minus.requires_grad = True
                output_minus = rms_norm(x_minus).sum()

                # Numerical gradient
                numerical_grad[i, j] = (output_plus - output_minus) / (2 * eps)

        # Compare analytical and numerical gradients
        # Use relaxed tolerance for numerical gradient approximation
        assert torch.allclose(analytical_grad, numerical_grad, atol=1e-2, rtol=1e-2)


class TestCompareWithLayerNorm:
    """Test comparison function between RMSNorm and LayerNorm."""

    def test_compare_returns_both_outputs(self):
        """Test that compare function returns both outputs."""
        x = torch.randn(2, 8, 128)
        rms_output, ln_output = compare_with_layernorm(x)

        assert rms_output.shape == x.shape
        assert ln_output.shape == x.shape

    def test_compare_outputs_differ(self):
        """Test that RMSNorm and LayerNorm produce different outputs."""
        # Use non-zero mean input to ensure difference
        x = torch.randn(2, 8, 128) + 5.0
        rms_output, ln_output = compare_with_layernorm(x)

        # They should be different (not identical)
        assert not torch.allclose(rms_output, ln_output, atol=1e-6)

    def test_compare_custom_normalized_shape(self):
        """Test comparison with custom normalized_shape."""
        x = torch.randn(4, 256)
        rms_output, ln_output = compare_with_layernorm(x, normalized_shape=256)

        assert rms_output.shape == x.shape
        assert ln_output.shape == x.shape

    def test_compare_deterministic(self):
        """Test that comparison is deterministic."""
        x = torch.randn(2, 128)

        rms_out1, ln_out1 = compare_with_layernorm(x)
        rms_out2, ln_out2 = compare_with_layernorm(x)

        # Same weights should produce same outputs
        assert torch.allclose(rms_out1, rms_out2, atol=1e-7)
        assert torch.allclose(ln_out1, ln_out2, atol=1e-7)


class TestAnalyzeDifference:
    """Test the analyze_difference function."""

    def test_analyze_returns_dict(self):
        """Test that analyze_difference returns proper dictionary."""
        x = torch.randn(2, 128)
        result = analyze_difference(x)

        assert isinstance(result, dict)
        assert 'rms_output' in result
        assert 'ln_output' in result
        assert 'max_abs_diff' in result
        assert 'mean_abs_diff' in result
        assert 'relative_diff' in result

    def test_analyze_metrics_positive(self):
        """Test that difference metrics are positive."""
        x = torch.randn(2, 128) + 3.0  # Non-zero mean
        result = analyze_difference(x)

        assert result['max_abs_diff'] >= 0
        assert result['mean_abs_diff'] >= 0
        assert result['relative_diff'] >= 0

    def test_analyze_zero_mean_input(self):
        """Test analysis with zero-mean input."""
        # Zero-mean input should show difference since RMSNorm doesn't center
        x = torch.randn(4, 256)
        x = x - x.mean(dim=-1, keepdim=True)

        result = analyze_difference(x)

        # Should have some difference
        assert result['mean_abs_diff'] > 0


class TestEdgeCases:
    """Test edge cases and special scenarios."""

    def test_single_sample(self):
        """Test with single sample (batch_size=1)."""
        rms_norm = RMSNorm(128)
        x = torch.randn(1, 128)
        output = rms_norm(x)

        assert output.shape == x.shape

    def test_single_feature(self):
        """Test with single feature dimension."""
        rms_norm = RMSNorm(1)
        x = torch.randn(4, 1)
        output = rms_norm(x)

        assert output.shape == x.shape

    def test_all_zeros_input(self):
        """Test with all-zero input."""
        rms_norm = RMSNorm(128)
        x = torch.zeros(4, 128)
        output = rms_norm(x)

        # Should not crash, output should be zero (or near-zero due to eps)
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()

    def test_constant_input(self):
        """Test with constant input values."""
        rms_norm = RMSNorm(128)
        x = torch.ones(4, 128) * 5.0
        output = rms_norm(x)

        # All values same -> RMS = constant -> normalized should be constant
        # output ≈ 5 / sqrt(25 + eps) ≈ 1.0 (since weight initialized to 1)
        expected_rms = torch.sqrt(torch.tensor(25.0 + 1e-6))
        expected = 5.0 / expected_rms

        assert torch.allclose(output, torch.ones_like(output) * expected, atol=1e-5)


class TestDifferentDtypes:
    """Test RMSNorm with different data types."""

    def test_float32(self):
        """Test with float32 tensors."""
        rms_norm = RMSNorm(128)
        x = torch.randn(4, 128, dtype=torch.float32)
        output = rms_norm(x)

        assert output.dtype == torch.float32

    def test_float64(self):
        """Test with float64 tensors."""
        rms_norm = RMSNorm(128)
        rms_norm.double()  # Convert to float64
        x = torch.randn(4, 128, dtype=torch.float64)
        output = rms_norm(x)

        assert output.dtype == torch.float64


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v", "--tb=short"])
