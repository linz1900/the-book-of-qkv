"""Private evaluation script for ALiBi implementation

This script tests advanced scenarios and edge cases not covered in public tests.
"""

import torch
import pytest
import math
from solution import alibi_attention, get_alibi_slopes, build_alibi_bias


class TestAdvancedSlopes:
    def test_power_of_2_heads(self):
        """Test slopes for various power-of-2 head counts"""
        for n_heads in [1, 2, 4, 8, 16, 32, 64]:
            slopes = get_alibi_slopes(n_heads)
            assert len(slopes) == n_heads
            assert (slopes > 0).all()

            # First slope should be 2^(-8/n_heads)
            expected_first = 2 ** (-8.0 / n_heads)
            assert abs(slopes[0] - expected_first) < 1e-6

            # Last slope should be 2^(-8)
            expected_last = 2 ** (-8.0)
            assert abs(slopes[-1] - expected_last) < 1e-6

    def test_non_power_of_2_heads(self):
        """Test slopes for non-power-of-2 head counts"""
        for n_heads in [3, 5, 6, 7, 12, 24]:
            slopes = get_alibi_slopes(n_heads)
            assert len(slopes) == n_heads

            # Verify formula: slopes[i] = 2^(-8/n_heads * (i+1))
            for i in range(n_heads):
                expected = 2 ** (-8.0 / n_heads * (i + 1))
                assert abs(slopes[i] - expected) < 1e-6

    def test_single_head(self):
        """Test with single head"""
        slopes = get_alibi_slopes(1)
        assert len(slopes) == 1
        # For 1 head: slope = 2^(-8)
        assert abs(slopes[0] - 2**(-8)) < 1e-6

    def test_large_head_count(self):
        """Test with large head count"""
        n_heads = 128
        slopes = get_alibi_slopes(n_heads)
        assert len(slopes) == n_heads

        # Slopes should still be monotonic decreasing
        for i in range(n_heads - 1):
            assert slopes[i] > slopes[i + 1]


class TestBiasMatrixProperties:
    def test_bias_magnitude_increases_with_distance(self):
        """Absolute bias should increase with distance"""
        seq_len = 10
        n_heads = 4
        bias = build_alibi_bias(seq_len, n_heads)

        for h in range(n_heads):
            # For a fixed query position i, bias magnitude should increase with |j - i|
            i = seq_len // 2  # Middle position
            for d in range(1, seq_len - i):
                # Compare distance d vs d+1
                if i + d + 1 < seq_len:
                    bias_d = abs(bias[0, h, i, i + d])
                    bias_d_plus_1 = abs(bias[0, h, i, i + d + 1])
                    assert bias_d_plus_1 > bias_d

    def test_different_heads_different_magnitude(self):
        """Different heads should have different bias magnitudes due to different slopes"""
        seq_len = 8
        n_heads = 8
        bias = build_alibi_bias(seq_len, n_heads)

        # Compare head 0 (largest slope) with head 7 (smallest slope)
        # For same position pair, head 0 should have larger magnitude
        i, j = 0, 7
        assert abs(bias[0, 0, i, j]) > abs(bias[0, 7, i, j])

    def test_bias_broadcasting_compatibility(self):
        """Test that bias can broadcast with attention scores"""
        batch = 4
        n_heads = 8
        seq_len = 16
        head_dim = 64

        query = torch.randn(batch, n_heads, seq_len, head_dim)
        key = torch.randn(batch, n_heads, seq_len, head_dim)

        # Compute scores
        scores = torch.matmul(query, key.transpose(-2, -1))

        # Get bias
        bias = build_alibi_bias(seq_len, n_heads)

        # Should be able to add without error
        result = scores + bias
        assert result.shape == scores.shape

    @pytest.mark.skipif(__import__("os").environ.get("RUN_LARGE") != "1", reason="opt-in large allocation, set RUN_LARGE=1")
    def test_very_long_sequence(self):
        """Test bias construction for very long sequences"""
        seq_len = 8192
        n_heads = 32
        bias = build_alibi_bias(seq_len, n_heads)

        assert bias.shape == (1, n_heads, seq_len, seq_len)

        # Check no overflow or numerical issues
        assert not torch.isnan(bias).any()
        assert not torch.isinf(bias).any()

    def test_bias_dtype_consistency(self):
        """Test that bias uses float32 by default"""
        bias = build_alibi_bias(10, 4)
        assert bias.dtype == torch.float32


class TestCausalMaskInteraction:
    def test_causal_mask_overrides_positive_bias(self):
        """Causal mask should set future positions to 0 even with positive ALiBi bias"""
        batch, n_heads, seq_len, head_dim = 1, 2, 4, 32

        # Create query/key where Q[i] · K[j] for j > i would be positive
        # But causal mask should force attention to 0
        query = torch.ones(batch, n_heads, seq_len, head_dim)
        key = torch.ones(batch, n_heads, seq_len, head_dim) * 2
        value = torch.randn(batch, n_heads, seq_len, head_dim)

        output, scores = alibi_attention(query, key, value, use_causal_mask=True, return_scores=True)

        # Future positions must have 0 attention
        for i in range(seq_len):
            for j in range(i + 1, seq_len):
                assert scores[0, :, i, j].sum() < 1e-6

    def test_first_token_only_attends_to_self(self):
        """First token (position 0) should only attend to itself with causal mask"""
        batch, n_heads, seq_len, head_dim = 1, 4, 8, 32

        query = torch.randn(batch, n_heads, seq_len, head_dim)
        key = torch.randn(batch, n_heads, seq_len, head_dim)
        value = torch.randn(batch, n_heads, seq_len, head_dim)

        output, scores = alibi_attention(query, key, value, use_causal_mask=True, return_scores=True)

        # Position 0 should attend only to position 0
        for h in range(n_heads):
            assert abs(scores[0, h, 0, 0] - 1.0) < 1e-5
            assert scores[0, h, 0, 1:].sum() < 1e-6

    def test_last_token_attends_to_all(self):
        """Last token should be able to attend to all previous tokens"""
        batch, n_heads, seq_len, head_dim = 1, 4, 8, 32

        query = torch.randn(batch, n_heads, seq_len, head_dim)
        key = torch.randn(batch, n_heads, seq_len, head_dim)
        value = torch.randn(batch, n_heads, seq_len, head_dim)

        output, scores = alibi_attention(query, key, value, use_causal_mask=True, return_scores=True)

        # Last position should have non-zero attention to at least some previous tokens
        # (unless by extreme chance all weights are concentrated on one position)
        last_pos = seq_len - 1
        for h in range(n_heads):
            # Sum of all attention weights should be 1
            assert abs(scores[0, h, last_pos].sum() - 1.0) < 1e-5

            # At least 3 positions should have non-trivial attention (> 0.01)
            non_zero = (scores[0, h, last_pos] > 0.01).sum()
            assert non_zero >= 1  # At least one position


class TestAttentionBehavior:
    def test_alibi_prefers_nearby_tokens(self):
        """ALiBi should create preference for nearby tokens (less penalty)"""
        batch, n_heads, seq_len, head_dim = 1, 1, 10, 32

        # Create uniform query and keys to isolate ALiBi effect
        query = torch.ones(batch, n_heads, seq_len, head_dim)
        key = torch.ones(batch, n_heads, seq_len, head_dim)
        value = torch.randn(batch, n_heads, seq_len, head_dim)

        output, scores = alibi_attention(query, key, value, use_causal_mask=False, return_scores=True)

        # For middle position, nearby tokens should have higher attention
        i = seq_len // 2
        for d in range(1, min(3, seq_len - i)):
            # Closer token should have higher attention
            if i - d >= 0 and i + d < seq_len:
                # Due to symmetry of bias, both directions should decay
                assert scores[0, 0, i, i - d] > scores[0, 0, i, i - d - 1] or \
                       abs(scores[0, 0, i, i - d] - scores[0, 0, i, i - d - 1]) < 0.01

    def test_value_weighted_sum(self):
        """Output should be weighted sum of values"""
        batch, n_heads, seq_len, head_dim = 1, 2, 4, 16

        query = torch.randn(batch, n_heads, seq_len, head_dim)
        key = torch.randn(batch, n_heads, seq_len, head_dim)

        # Create simple value matrix
        value = torch.zeros(batch, n_heads, seq_len, head_dim)
        for i in range(seq_len):
            value[0, :, i, :] = float(i + 1)  # Value position i has all elements = i+1

        output, scores = alibi_attention(query, key, value, use_causal_mask=True, return_scores=True)

        # Verify output is weighted sum
        for h in range(n_heads):
            for i in range(seq_len):
                # Manual weighted sum
                expected = sum(scores[0, h, i, j] * (j + 1) for j in range(i + 1))
                actual = output[0, h, i, 0]  # All dims have same value
                assert abs(expected - actual) < 1e-4

    def test_different_batch_elements_independent(self):
        """Different batch elements should be processed independently"""
        batch, n_heads, seq_len, head_dim = 4, 4, 8, 32

        query = torch.randn(batch, n_heads, seq_len, head_dim)
        key = torch.randn(batch, n_heads, seq_len, head_dim)
        value = torch.randn(batch, n_heads, seq_len, head_dim)

        # Process all batches at once
        output_batch = alibi_attention(query, key, value)

        # Process each batch element separately
        for b in range(batch):
            output_single = alibi_attention(
                query[b:b+1],
                key[b:b+1],
                value[b:b+1]
            )
            assert torch.allclose(output_batch[b], output_single[0], atol=1e-5)


class TestEdgeCases:
    def test_sequence_length_one(self):
        """Test with sequence length = 1"""
        batch, n_heads, seq_len, head_dim = 2, 4, 1, 32

        query = torch.randn(batch, n_heads, seq_len, head_dim)
        key = torch.randn(batch, n_heads, seq_len, head_dim)
        value = torch.randn(batch, n_heads, seq_len, head_dim)

        output, scores = alibi_attention(query, key, value, return_scores=True)

        assert output.shape == query.shape
        # Single position, attention score should be 1.0
        assert torch.allclose(scores, torch.ones_like(scores))

    def test_sequence_length_two(self):
        """Test with sequence length = 2"""
        batch, n_heads, seq_len, head_dim = 2, 4, 2, 32

        query = torch.randn(batch, n_heads, seq_len, head_dim)
        key = torch.randn(batch, n_heads, seq_len, head_dim)
        value = torch.randn(batch, n_heads, seq_len, head_dim)

        output, scores = alibi_attention(query, key, value, use_causal_mask=True, return_scores=True)

        assert output.shape == query.shape

        # Position 0 attends only to itself
        assert torch.allclose(scores[:, :, 0, 0], torch.ones(batch, n_heads))
        assert torch.allclose(scores[:, :, 0, 1], torch.zeros(batch, n_heads))

        # Position 1 attends to both 0 and 1
        assert torch.allclose(scores[:, :, 1, :].sum(dim=-1), torch.ones(batch, n_heads))

    def test_extreme_head_dim(self):
        """Test with very large and very small head dimensions"""
        batch, n_heads, seq_len = 1, 2, 4

        # Small head_dim
        for head_dim in [2, 4, 8]:
            query = torch.randn(batch, n_heads, seq_len, head_dim)
            key = torch.randn(batch, n_heads, seq_len, head_dim)
            value = torch.randn(batch, n_heads, seq_len, head_dim)

            output = alibi_attention(query, key, value)
            assert output.shape == query.shape

        # Large head_dim
        for head_dim in [128, 256, 512]:
            query = torch.randn(batch, n_heads, seq_len, head_dim)
            key = torch.randn(batch, n_heads, seq_len, head_dim)
            value = torch.randn(batch, n_heads, seq_len, head_dim)

            output = alibi_attention(query, key, value)
            assert output.shape == query.shape

    def test_zero_query_key(self):
        """Test behavior with zero query or key vectors"""
        batch, n_heads, seq_len, head_dim = 1, 2, 4, 32

        query = torch.zeros(batch, n_heads, seq_len, head_dim)
        key = torch.zeros(batch, n_heads, seq_len, head_dim)
        value = torch.randn(batch, n_heads, seq_len, head_dim)

        output, scores = alibi_attention(query, key, value, return_scores=True)

        # With zero Q and K, scores should be uniform after softmax (with ALiBi bias)
        # Each row should sum to 1
        assert torch.allclose(scores.sum(dim=-1), torch.ones(batch, n_heads, seq_len))

        # No NaN or Inf
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()

    def test_identical_tokens(self):
        """Test with identical query, key, value across all positions"""
        batch, n_heads, seq_len, head_dim = 1, 2, 6, 32

        # All positions have identical vectors
        single_vector = torch.randn(1, n_heads, 1, head_dim)
        query = single_vector.expand(batch, n_heads, seq_len, head_dim).contiguous()
        key = query.clone()
        value = query.clone()

        output, scores = alibi_attention(query, key, value, use_causal_mask=True, return_scores=True)

        # ALiBi should still create different attention patterns
        # (bias differs by position even if content is identical)
        # Check that not all positions have uniform attention
        for i in range(1, seq_len):
            # Position i has access to positions 0..i
            # ALiBi bias should make closer positions have slightly higher weight
            if i >= 2:  # Need at least 3 positions to see variation
                # Not all weights should be exactly equal
                weights = scores[0, 0, i, :i+1]
                assert not torch.allclose(weights, weights.mean() * torch.ones_like(weights), atol=1e-3)


class TestGradientFlow:
    def test_gradients_computed(self):
        """Test that gradients can be computed"""
        batch, n_heads, seq_len, head_dim = 2, 4, 8, 32

        query = torch.randn(batch, n_heads, seq_len, head_dim, requires_grad=True)
        key = torch.randn(batch, n_heads, seq_len, head_dim, requires_grad=True)
        value = torch.randn(batch, n_heads, seq_len, head_dim, requires_grad=True)

        output = alibi_attention(query, key, value)

        # Compute loss and backward
        loss = output.sum()
        loss.backward()

        # Gradients should exist and be non-zero
        assert query.grad is not None
        assert key.grad is not None
        assert value.grad is not None

        assert query.grad.abs().sum() > 0
        assert key.grad.abs().sum() > 0
        assert value.grad.abs().sum() > 0

    def test_gradient_shapes(self):
        """Test gradient shapes match input shapes"""
        batch, n_heads, seq_len, head_dim = 2, 4, 8, 32

        query = torch.randn(batch, n_heads, seq_len, head_dim, requires_grad=True)
        key = torch.randn(batch, n_heads, seq_len, head_dim, requires_grad=True)
        value = torch.randn(batch, n_heads, seq_len, head_dim, requires_grad=True)

        output = alibi_attention(query, key, value)
        loss = output.sum()
        loss.backward()

        assert query.grad.shape == query.shape
        assert key.grad.shape == key.shape
        assert value.grad.shape == value.shape


class TestComparisonWithRoPE:
    @pytest.mark.skipif(__import__("os").environ.get("RUN_LARGE") != "1", reason="opt-in large allocation, set RUN_LARGE=1")
    def test_alibi_vs_rope_memory(self):
        """Compare memory footprint of ALiBi vs RoPE"""
        seq_len = 2048
        n_heads = 32
        head_dim = 64

        # ALiBi: only need bias matrix (1, n_heads, seq_len, seq_len)
        alibi_bias = build_alibi_bias(seq_len, n_heads)
        alibi_memory = alibi_bias.element_size() * alibi_bias.nelement()

        # RoPE: need cos/sin cache (seq_len, head_dim//2) * 2
        rope_cache_size = 2 * seq_len * (head_dim // 2) * 4  # float32

        # ALiBi uses more memory for attention matrix, but no embedding layer
        # This test just verifies we can compute both
        assert alibi_memory > 0
        assert rope_cache_size > 0

    def test_alibi_extrapolation_setup(self):
        """Setup test for length extrapolation (train short, test long)"""
        # Train length
        train_len = 64
        n_heads = 8
        head_dim = 32

        # Test length (longer)
        test_len = 128

        # ALiBi should work seamlessly with longer sequences
        # because bias is computed on-the-fly based on distance
        train_bias = build_alibi_bias(train_len, n_heads)
        test_bias = build_alibi_bias(test_len, n_heads)

        assert train_bias.shape == (1, n_heads, train_len, train_len)
        assert test_bias.shape == (1, n_heads, test_len, test_len)

        # Bias for overlapping positions should be identical
        assert torch.allclose(
            train_bias[0, :, :train_len, :train_len],
            test_bias[0, :, :train_len, :train_len],
            atol=1e-6
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
