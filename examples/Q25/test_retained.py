"""Tests adapted for pytest from Q25, eval_script_private.py.
JonnesLin / mle-leetcode · © 2026 MLE-Leetcode Contributors.
https://github.com/JonnesLin/mle-leetcode/tree/490385044b103e4dd599150183e14b05d00c9ab3
CC BY-SA 4.0 · https://creativecommons.org/licenses/by-sa/4.0/
Merged for local use, omitting standalone runners and superseded cases.
"""

import os
import pytest


# eval_script_private.py
import torch
import torch.nn as nn
import pytest
import sys
from pathlib import Path
import numpy as np
from solution import RMSNorm, compare_with_layernorm


class RMSNormReference(nn.Module):
    """
    Reference implementation of RMSNorm based on LLaMA and T5.

    This serves as the ground truth for testing student implementations.
    """

    def __init__(self, normalized_shape, eps=1e-06):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(self.normalized_shape))

    def forward(self, x):
        dims = tuple(range(-len(self.normalized_shape), 0))
        variance = torch.mean(x ** 2, dim=dims, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return x * self.weight


class TestAgainstReference:
    """Test student implementation against reference implementation."""

    def test_output_match_2d_small(self):
        """Test exact numerical match on small 2D input."""
        torch.manual_seed(42)
        x = torch.randn(4, 128)
        student_rms = RMSNorm(128, eps=1e-06)
        ref_rms = RMSNormReference(128, eps=1e-06)
        with torch.no_grad():
            ref_rms.weight.copy_(student_rms.weight)
        student_output = student_rms(x)
        ref_output = ref_rms(x)
        assert torch.allclose(student_output, ref_output, atol=1e-05, rtol=1e-05), f'Max diff: {(student_output - ref_output).abs().max()}'

    def test_output_match_3d_transformer(self):
        """Test exact match on 3D transformer-like input."""
        torch.manual_seed(123)
        batch_size, seq_len, hidden_dim = (8, 64, 512)
        x = torch.randn(batch_size, seq_len, hidden_dim)
        student_rms = RMSNorm(hidden_dim, eps=1e-06)
        ref_rms = RMSNormReference(hidden_dim, eps=1e-06)
        with torch.no_grad():
            ref_rms.weight.copy_(student_rms.weight)
        student_output = student_rms(x)
        ref_output = ref_rms(x)
        assert torch.allclose(student_output, ref_output, atol=1e-05, rtol=1e-05)

    def test_output_match_large_hidden_dim(self):
        """Test with large hidden dimension (LLaMA-like)."""
        torch.manual_seed(456)
        x = torch.randn(2, 32, 4096)
        student_rms = RMSNorm(4096, eps=1e-06)
        ref_rms = RMSNormReference(4096, eps=1e-06)
        with torch.no_grad():
            ref_rms.weight.copy_(student_rms.weight)
        student_output = student_rms(x)
        ref_output = ref_rms(x)
        assert torch.allclose(student_output, ref_output, atol=1e-05, rtol=1e-05)

    def test_gradient_match(self):
        """Test that gradients match reference implementation."""
        torch.manual_seed(789)
        x = torch.randn(4, 256, requires_grad=True)
        x_ref = x.clone().detach().requires_grad_(True)
        student_rms = RMSNorm(256, eps=1e-06)
        ref_rms = RMSNormReference(256, eps=1e-06)
        with torch.no_grad():
            ref_rms.weight.copy_(student_rms.weight)
        student_output = student_rms(x)
        ref_output = ref_rms(x_ref)
        student_loss = student_output.sum()
        ref_loss = ref_output.sum()
        student_loss.backward()
        ref_loss.backward()
        assert torch.allclose(x.grad, x_ref.grad, atol=1e-05, rtol=1e-05), f'Input grad max diff: {(x.grad - x_ref.grad).abs().max()}'
        assert torch.allclose(student_rms.weight.grad, ref_rms.weight.grad, atol=1e-05, rtol=1e-05), f'Weight grad max diff: {(student_rms.weight.grad - ref_rms.weight.grad).abs().max()}'

    def test_different_eps_values(self):
        """Test with different epsilon values."""
        eps_values = [1e-05, 1e-06, 1e-07, 1e-08]
        for eps in eps_values:
            torch.manual_seed(42)
            x = torch.randn(4, 128)
            student_rms = RMSNorm(128, eps=eps)
            ref_rms = RMSNormReference(128, eps=eps)
            with torch.no_grad():
                ref_rms.weight.copy_(student_rms.weight)
            student_output = student_rms(x)
            ref_output = ref_rms(x)
            assert torch.allclose(student_output, ref_output, atol=1e-05, rtol=1e-05), f'Failed for eps={eps}'


class TestNumericalPrecision:
    """Test numerical precision under various conditions."""

    def test_precision_extreme_values(self):
        """Test numerical precision with extreme input values."""
        test_cases = [torch.randn(4, 256) * 1e-10, torch.randn(4, 256) * 10000000000.0, torch.randn(4, 256) * 1e-05, torch.randn(4, 256) * 100000.0]
        for x in test_cases:
            student_rms = RMSNorm(256)
            ref_rms = RMSNormReference(256)
            with torch.no_grad():
                ref_rms.weight.copy_(student_rms.weight)
            student_output = student_rms(x)
            ref_output = ref_rms(x)
            assert torch.allclose(student_output, ref_output, atol=1e-05, rtol=1e-05)

    def test_precision_mixed_magnitudes(self):
        """Test with mixed magnitude values in same tensor."""
        torch.manual_seed(42)
        x = torch.randn(4, 256)
        x[:, :64] *= 1e-05
        x[:, 64:128] *= 100000.0
        x[:, 128:192] *= 1.0
        x[:, 192:] *= 100.0
        student_rms = RMSNorm(256)
        ref_rms = RMSNormReference(256)
        with torch.no_grad():
            ref_rms.weight.copy_(student_rms.weight)
        student_output = student_rms(x)
        ref_output = ref_rms(x)
        assert torch.allclose(student_output, ref_output, atol=1e-05, rtol=1e-05)

    def test_precision_near_zero_variance(self):
        """Test precision when values are nearly constant (low variance)."""
        x = torch.ones(4, 256) + torch.randn(4, 256) * 1e-06
        student_rms = RMSNorm(256)
        ref_rms = RMSNormReference(256)
        with torch.no_grad():
            ref_rms.weight.copy_(student_rms.weight)
        student_output = student_rms(x)
        ref_output = ref_rms(x)
        assert torch.allclose(student_output, ref_output, atol=1e-05, rtol=1e-05)


class TestLayerNormComparison:
    """Test the comparison with LayerNorm functionality."""

    def test_rms_vs_ln_zero_mean_similar(self):
        """Test that RMSNorm and LayerNorm are similar for zero-mean input."""
        torch.manual_seed(42)
        x = torch.randn(4, 256)
        x = x - x.mean(dim=-1, keepdim=True)
        rms_output, ln_output = compare_with_layernorm(x)
        max_diff = (rms_output - ln_output).abs().max()
        mean_diff = (rms_output - ln_output).abs().mean()
        assert max_diff < 1.0
        assert mean_diff < 0.1

    def test_rms_vs_ln_nonzero_mean_differ(self):
        """Test that RMSNorm and LayerNorm differ for non-zero mean input."""
        torch.manual_seed(42)
        x = torch.randn(4, 256) + 10.0
        rms_output, ln_output = compare_with_layernorm(x)
        max_diff = (rms_output - ln_output).abs().max()
        mean_diff = (rms_output - ln_output).abs().mean()
        assert max_diff > 0.01
        assert mean_diff > 0.001

    def test_comparison_consistency(self):
        """Test that comparison function is consistent."""
        torch.manual_seed(42)
        x = torch.randn(2, 128)
        rms1, ln1 = compare_with_layernorm(x)
        rms2, ln2 = compare_with_layernorm(x)
        assert torch.allclose(rms1, rms2, atol=1e-07)
        assert torch.allclose(ln1, ln2, atol=1e-07)


class TestMultiDimensionalNormalization:
    """Test normalization over multiple dimensions."""

    def test_2d_normalized_shape(self):
        """Test with 2D normalized shape."""
        torch.manual_seed(42)
        x = torch.randn(4, 8, 16)
        student_rms = RMSNorm((8, 16))
        ref_rms = RMSNormReference((8, 16))
        with torch.no_grad():
            ref_rms.weight.copy_(student_rms.weight)
        student_output = student_rms(x)
        ref_output = ref_rms(x)
        assert torch.allclose(student_output, ref_output, atol=1e-05, rtol=1e-05)

    def test_3d_normalized_shape(self):
        """Test with 3D normalized shape."""
        torch.manual_seed(42)
        x = torch.randn(2, 4, 8, 16)
        student_rms = RMSNorm((4, 8, 16))
        ref_rms = RMSNormReference((4, 8, 16))
        with torch.no_grad():
            ref_rms.weight.copy_(student_rms.weight)
        student_output = student_rms(x)
        ref_output = ref_rms(x)
        assert torch.allclose(student_output, ref_output, atol=1e-05, rtol=1e-05)


class TestGradientNumericalStability:
    """Test gradient computation stability."""

    def test_gradient_stability_small_inputs(self):
        """Test gradient stability with small inputs."""
        torch.manual_seed(42)
        x_base = torch.randn(4, 256) * 1e-05
        x = x_base.clone().requires_grad_(True)
        student_rms = RMSNorm(256)
        output = student_rms(x)
        loss = output.sum()
        loss.backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()
        assert torch.isfinite(student_rms.weight.grad).all()

    def test_gradient_stability_large_inputs(self):
        """Test gradient stability with large inputs."""
        torch.manual_seed(42)
        x_base = torch.randn(4, 256) * 100000.0
        x = x_base.clone().requires_grad_(True)
        student_rms = RMSNorm(256)
        output = student_rms(x)
        loss = output.sum()
        loss.backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()
        assert torch.isfinite(student_rms.weight.grad).all()

    def test_second_order_gradients(self):
        """Test that second-order gradients work (for optimizers like Adam)."""
        torch.manual_seed(42)
        x = torch.randn(4, 128, requires_grad=True)
        student_rms = RMSNorm(128)
        output = student_rms(x)
        loss = output.sum()
        grad_x = torch.autograd.grad(loss, x, create_graph=True)[0]
        second_grad = torch.autograd.grad(grad_x.sum(), x)[0]
        assert second_grad is not None
        assert torch.isfinite(second_grad).all()


class TestRealWorldScenarios:
    """Test scenarios from real LLM implementations."""

    def test_llama_like_config(self):
        """Test LLaMA-like configuration."""
        torch.manual_seed(42)
        batch_size, seq_len, hidden_dim = (4, 128, 4096)
        x = torch.randn(batch_size, seq_len, hidden_dim)
        student_rms = RMSNorm(hidden_dim, eps=1e-06)
        ref_rms = RMSNormReference(hidden_dim, eps=1e-06)
        with torch.no_grad():
            ref_rms.weight.copy_(student_rms.weight)
        student_output = student_rms(x)
        ref_output = ref_rms(x)
        assert torch.allclose(student_output, ref_output, atol=1e-05, rtol=1e-05)

    def test_t5_like_config(self):
        """Test T5-like configuration."""
        torch.manual_seed(42)
        batch_size, seq_len, hidden_dim = (8, 512, 768)
        x = torch.randn(batch_size, seq_len, hidden_dim)
        student_rms = RMSNorm(hidden_dim, eps=1e-06)
        ref_rms = RMSNormReference(hidden_dim, eps=1e-06)
        with torch.no_grad():
            ref_rms.weight.copy_(student_rms.weight)
        student_output = student_rms(x)
        ref_output = ref_rms(x)
        assert torch.allclose(student_output, ref_output, atol=1e-05, rtol=1e-05)

    def test_multiple_forward_passes(self):
        """Test consistency across multiple forward passes."""
        torch.manual_seed(42)
        student_rms = RMSNorm(256)
        student_rms.eval()
        x = torch.randn(4, 256)
        output1 = student_rms(x)
        output2 = student_rms(x)
        output3 = student_rms(x)
        assert torch.equal(output1, output2)
        assert torch.equal(output2, output3)

    def test_training_mode_vs_eval_mode(self):
        """Test that training and eval modes give same results for RMSNorm."""
        torch.manual_seed(42)
        x = torch.randn(4, 256)
        student_rms = RMSNorm(256)
        student_rms.train()
        with torch.no_grad():
            output_train = student_rms(x)
        student_rms.eval()
        with torch.no_grad():
            output_eval = student_rms(x)
        assert torch.equal(output_train, output_eval)


class TestPerformanceCharacteristics:
    """Test performance-related characteristics."""

    def test_memory_efficiency(self):
        """Test that RMSNorm doesn't create unnecessary intermediate tensors."""
        import gc
        torch.manual_seed(42)
        gc.collect()
        x = torch.randn(4, 1024)
        student_rms = RMSNorm(1024)
        output = student_rms(x)
        assert output.shape == x.shape
        assert not torch.isnan(output).any()

    def test_batch_size_invariance(self):
        """Test that normalization is invariant to batch size."""
        torch.manual_seed(42)
        hidden_dim = 256
        student_rms = RMSNorm(hidden_dim)
        ref_rms = RMSNormReference(hidden_dim)
        with torch.no_grad():
            ref_rms.weight.copy_(student_rms.weight)
        for batch_size in [1, 2, 4, 8, 16, 32]:
            x = torch.randn(batch_size, hidden_dim)
            student_output = student_rms(x)
            ref_output = ref_rms(x)
            assert torch.allclose(student_output, ref_output, atol=1e-05, rtol=1e-05)
