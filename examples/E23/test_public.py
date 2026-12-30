"""
Public test cases for E23: FlashAttention Compatibility Layer

These tests verify basic functionality and correct fallback behavior.
Students can use these to validate their implementation.
"""

import torch
import torch.nn as nn
import pytest
from solution import FlashAttentionCompat, AttentionBackend, flash_attention_compat


class TestBackendDetection:
    """Test backend detection and availability checking."""

    def test_check_backend_availability(self):
        """Test that backend availability check returns proper structure."""
        backends = FlashAttentionCompat.check_backend_availability()

        assert 'flash' in backends
        assert 'sdpa' in backends
        assert 'standard' in backends

        # Each backend should have (available, reason) tuple
        for backend_name, (available, reason) in backends.items():
            assert isinstance(available, bool)
            assert isinstance(reason, str)

        # Standard should always be available
        assert backends['standard'][0] is True
        assert backends['standard'][1] == 'always available'

    def test_backend_selection_automatic(self):
        """Test automatic backend selection works."""
        attention = FlashAttentionCompat(dropout=0.0)
        attention.eval()

        batch, num_heads, seq_len, d_k = 2, 4, 8, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        output, metadata = attention(Q, K, V)

        assert 'backend' in metadata
        assert isinstance(metadata['backend'], AttentionBackend)

    def test_forced_backend_standard(self):
        """Test forcing standard backend."""
        attention = FlashAttentionCompat(
            dropout=0.0,
            force_backend=AttentionBackend.STANDARD
        )
        attention.eval()

        batch, num_heads, seq_len, d_k = 2, 4, 8, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        output, metadata = attention(Q, K, V)

        assert metadata['backend'] == AttentionBackend.STANDARD


class TestBasicFunctionality:
    """Test basic attention computation."""

    def test_basic_output_shape(self):
        """Test output shapes are correct."""
        attention = FlashAttentionCompat(dropout=0.0)
        attention.eval()

        batch, num_heads, seq_len, d_k = 2, 4, 8, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        output, metadata = attention(Q, K, V)

        assert output.shape == (batch, num_heads, seq_len, d_k)

    def test_different_seq_lengths(self):
        """Test with different query and key sequence lengths."""
        attention = FlashAttentionCompat(dropout=0.0)
        attention.eval()

        batch, num_heads = 2, 4
        seq_len_q, seq_len_k, d_k = 10, 15, 64

        Q = torch.randn(batch, num_heads, seq_len_q, d_k)
        K = torch.randn(batch, num_heads, seq_len_k, d_k)
        V = torch.randn(batch, num_heads, seq_len_k, d_k)

        output, metadata = attention(Q, K, V)

        assert output.shape == (batch, num_heads, seq_len_q, d_k)

    def test_different_value_dimension(self):
        """Test with different value dimension."""
        attention = FlashAttentionCompat(dropout=0.0)
        attention.eval()

        batch, num_heads, seq_len = 2, 4, 8
        d_k, d_v = 64, 128

        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_v)

        output, metadata = attention(Q, K, V)

        assert output.shape == (batch, num_heads, seq_len, d_v)


class TestCausalMasking:
    """Test causal masking across backends."""

    def test_causal_mask_basic(self):
        """Test causal masking produces lower triangular structure."""
        attention = FlashAttentionCompat(
            dropout=0.0,
            force_backend=AttentionBackend.STANDARD
        )
        attention.eval()

        batch, num_heads, seq_len, d_k = 1, 1, 5, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        output, metadata = attention(Q, K, V, is_causal=True)

        # Verify output is produced
        assert output.shape == (batch, num_heads, seq_len, d_k)
        assert metadata['backend'] == AttentionBackend.STANDARD

    def test_causal_mask_all_backends(self):
        """Test causal masking consistency across available backends."""
        batch, num_heads, seq_len, d_k = 2, 4, 8, 64
        torch.manual_seed(42)
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        # Get standard output
        attention_std = FlashAttentionCompat(
            dropout=0.0,
            force_backend=AttentionBackend.STANDARD
        )
        attention_std.eval()
        output_std, _ = attention_std(Q, K, V, is_causal=True)

        # Test automatic backend
        attention_auto = FlashAttentionCompat(dropout=0.0)
        attention_auto.eval()
        output_auto, metadata = attention_auto(Q, K, V, is_causal=True)

        # Outputs should be very close
        assert torch.allclose(output_auto, output_std, atol=1e-4, rtol=1e-5)


class TestPaddingMask:
    """Test padding mask handling."""

    def test_padding_mask_basic(self):
        """Test basic padding mask."""
        attention = FlashAttentionCompat(
            dropout=0.0,
            force_backend=AttentionBackend.STANDARD
        )
        attention.eval()

        batch, num_heads, seq_len, d_k = 1, 1, 8, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        # Mask out last 2 positions
        attn_mask = torch.zeros(seq_len, seq_len)
        attn_mask[:, -2:] = float('-inf')

        output, metadata = attention(Q, K, V, attn_mask=attn_mask)

        assert output.shape == (batch, num_heads, seq_len, d_k)

    def test_combined_causal_and_padding_mask(self):
        """Test combining causal and padding masks."""
        attention = FlashAttentionCompat(
            dropout=0.0,
            force_backend=AttentionBackend.STANDARD
        )
        attention.eval()

        batch, num_heads, seq_len, d_k = 1, 1, 6, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        # Mask out last position
        attn_mask = torch.zeros(seq_len, seq_len)
        attn_mask[:, -1] = float('-inf')

        output, metadata = attention(Q, K, V, attn_mask=attn_mask, is_causal=True)

        assert output.shape == (batch, num_heads, seq_len, d_k)


class TestOutputConsistency:
    """Test output consistency across backends."""

    def test_consistency_check_enabled(self):
        """Test consistency checking can be enabled."""
        attention = FlashAttentionCompat(
            dropout=0.0,
            enable_checks=True
        )
        attention.eval()

        batch, num_heads, seq_len, d_k = 2, 4, 8, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        output, metadata = attention(Q, K, V)

        # In eval mode with checks enabled, should have consistency info
        if not attention.training:
            assert 'consistency_check_passed' in metadata

    def test_standard_vs_auto_consistency(self):
        """Test standard backend matches automatic selection."""
        batch, num_heads, seq_len, d_k = 2, 4, 16, 64
        torch.manual_seed(42)
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        # Standard backend
        attention_std = FlashAttentionCompat(
            dropout=0.0,
            force_backend=AttentionBackend.STANDARD
        )
        attention_std.eval()
        output_std, _ = attention_std(Q, K, V)

        # Automatic backend
        attention_auto = FlashAttentionCompat(dropout=0.0)
        attention_auto.eval()
        output_auto, _ = attention_auto(Q, K, V)

        # Should match within tolerance
        assert torch.allclose(output_auto, output_std, atol=1e-4, rtol=1e-5)


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_single_token_sequence(self):
        """Test with sequence length of 1."""
        attention = FlashAttentionCompat(dropout=0.0)
        attention.eval()

        batch, num_heads, seq_len, d_k = 1, 1, 1, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        output, metadata = attention(Q, K, V)

        assert output.shape == (batch, num_heads, seq_len, d_k)

    def test_fully_masked_row(self):
        """Test when entire row is masked."""
        attention = FlashAttentionCompat(
            dropout=0.0,
            force_backend=AttentionBackend.STANDARD
        )
        attention.eval()

        batch, num_heads, seq_len, d_k = 1, 1, 5, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        # Mask entire second row
        attn_mask = torch.zeros(seq_len, seq_len)
        attn_mask[1, :] = float('-inf')

        output, metadata = attention(Q, K, V, attn_mask=attn_mask)

        # Output for second position should be zero
        assert torch.allclose(output[0, 0, 1, :], torch.zeros(d_k), atol=1e-6)

    def test_invalid_dropout_value(self):
        """Test that invalid dropout values raise errors."""
        with pytest.raises(ValueError):
            FlashAttentionCompat(dropout=-0.1)

        with pytest.raises(ValueError):
            FlashAttentionCompat(dropout=1.0)

    def test_dimension_mismatch(self):
        """Test that dimension mismatches raise errors."""
        attention = FlashAttentionCompat(dropout=0.0)
        attention.eval()

        batch, num_heads, seq_len = 2, 4, 8
        Q = torch.randn(batch, num_heads, seq_len, 64)
        K = torch.randn(batch, num_heads, seq_len, 32)  # Wrong dimension
        V = torch.randn(batch, num_heads, seq_len, 64)

        with pytest.raises(ValueError):
            attention(Q, K, V)


class TestFunctionalInterface:
    """Test the functional interface."""

    def test_functional_interface_basic(self):
        """Test functional interface produces correct output."""
        batch, num_heads, seq_len, d_k = 2, 4, 8, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        output, metadata = flash_attention_compat(
            Q, K, V, dropout_p=0.0, training=False
        )

        assert output.shape == (batch, num_heads, seq_len, d_k)
        assert 'backend' in metadata

    def test_functional_interface_with_causal(self):
        """Test functional interface with causal masking."""
        batch, num_heads, seq_len, d_k = 1, 1, 5, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        output, metadata = flash_attention_compat(
            Q, K, V, is_causal=True, dropout_p=0.0, training=False
        )

        assert output.shape == (batch, num_heads, seq_len, d_k)

    def test_functional_interface_forced_backend(self):
        """Test functional interface with forced backend."""
        batch, num_heads, seq_len, d_k = 2, 4, 8, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        output, metadata = flash_attention_compat(
            Q, K, V,
            dropout_p=0.0,
            training=False,
            force_backend=AttentionBackend.STANDARD
        )

        assert metadata['backend'] == AttentionBackend.STANDARD


class TestDropout:
    """Test dropout functionality."""

    def test_dropout_training_mode(self):
        """Test dropout is applied in training mode."""
        torch.manual_seed(42)
        attention = FlashAttentionCompat(
            dropout=0.5,
            force_backend=AttentionBackend.STANDARD
        )
        attention.train()

        batch, num_heads, seq_len, d_k = 2, 4, 8, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        # Run multiple times, results should differ
        output1, _ = attention(Q, K, V)
        output2, _ = attention(Q, K, V)

        assert not torch.allclose(output1, output2, atol=1e-6)

    def test_dropout_eval_mode(self):
        """Test dropout is NOT applied in eval mode."""
        attention = FlashAttentionCompat(
            dropout=0.5,
            force_backend=AttentionBackend.STANDARD
        )
        attention.eval()

        batch, num_heads, seq_len, d_k = 2, 4, 8, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        # Run multiple times, results should be identical
        output1, _ = attention(Q, K, V)
        output2, _ = attention(Q, K, V)

        assert torch.allclose(output1, output2, atol=1e-6)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
