"""
Private evaluation script for Q22: FlashAttention Compatibility Layer

This script tests fallback logic, output consistency, and mask semantics
across different backends with comprehensive edge cases.

Grading Criteria:
- Correctness (output matches reference): 40 points
- Fallback logic (detection, selection, graceful degradation): 25 points
- Mask consistency (padding, causal, combined): 20 points
- Edge cases (robustness): 15 points

Total: 100 points
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pytest
from solution import FlashAttentionCompat, AttentionBackend, flash_attention_compat


def reference_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    training: bool = True
) -> torch.Tensor:
    """
    Reference implementation for comparison.
    """
    batch_size, num_heads, seq_len_q, d_k = query.shape
    seq_len_k = key.shape[2]

    # Compute scores
    attn_scores = torch.matmul(query, key.transpose(-2, -1)) / (d_k ** 0.5)

    # Apply causal mask
    if is_causal:
        causal_mask = torch.triu(
            torch.ones(seq_len_q, seq_len_k, dtype=torch.bool, device=query.device),
            diagonal=1
        )
        causal_mask_value = torch.zeros(seq_len_q, seq_len_k, dtype=query.dtype, device=query.device)
        causal_mask_value.masked_fill_(causal_mask, float('-inf'))

        if attn_mask is not None:
            attn_mask = attn_mask + causal_mask_value
        else:
            attn_mask = causal_mask_value

    # Apply attention mask
    if attn_mask is not None:
        attn_scores = attn_scores + attn_mask

    # Softmax
    attn_weights = F.softmax(attn_scores, dim=-1)
    attn_weights = torch.nan_to_num(attn_weights, nan=0.0)

    # Dropout
    if training and dropout_p > 0.0:
        attn_weights = F.dropout(attn_weights, p=dropout_p, training=True)

    # Output
    output = torch.matmul(attn_weights, value)

    return output


class TestCorrectness:
    """Test correctness against reference implementation (40 points)."""

    def test_basic_correctness_small(self):
        """Test basic correctness on small tensors (10 points)."""
        torch.manual_seed(42)
        attention = FlashAttentionCompat(dropout=0.0)
        attention.eval()

        batch, num_heads, seq_len, d_k = 2, 4, 8, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        output_student, _ = attention(Q, K, V)
        output_ref = reference_attention(Q, K, V, training=False)

        assert torch.allclose(output_student, output_ref, atol=1e-4, rtol=1e-5), \
            f"Output mismatch: max diff = {(output_student - output_ref).abs().max()}"

    def test_basic_correctness_large(self):
        """Test correctness on larger tensors (10 points)."""
        torch.manual_seed(123)
        attention = FlashAttentionCompat(dropout=0.0)
        attention.eval()

        batch, num_heads, seq_len, d_k = 8, 12, 64, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        output_student, _ = attention(Q, K, V)
        output_ref = reference_attention(Q, K, V, training=False)

        assert torch.allclose(output_student, output_ref, atol=1e-4, rtol=1e-5)

    def test_correctness_different_dimensions(self):
        """Test correctness with different Q/K lengths and d_v (10 points)."""
        torch.manual_seed(456)
        attention = FlashAttentionCompat(dropout=0.0)
        attention.eval()

        batch, num_heads = 4, 8
        seq_len_q, seq_len_k = 32, 48
        d_k, d_v = 64, 128

        Q = torch.randn(batch, num_heads, seq_len_q, d_k)
        K = torch.randn(batch, num_heads, seq_len_k, d_k)
        V = torch.randn(batch, num_heads, seq_len_k, d_v)

        output_student, _ = attention(Q, K, V)
        output_ref = reference_attention(Q, K, V, training=False)

        assert torch.allclose(output_student, output_ref, atol=1e-4, rtol=1e-5)

    def test_correctness_extreme_values(self):
        """Test correctness with extreme input values (10 points)."""
        torch.manual_seed(789)
        attention = FlashAttentionCompat(dropout=0.0)
        attention.eval()

        batch, num_heads, seq_len, d_k = 2, 4, 16, 64

        # Test with large values
        Q = torch.randn(batch, num_heads, seq_len, d_k) * 10
        K = torch.randn(batch, num_heads, seq_len, d_k) * 10
        V = torch.randn(batch, num_heads, seq_len, d_k) * 10

        output_student, _ = attention(Q, K, V)
        output_ref = reference_attention(Q, K, V, training=False)

        assert torch.allclose(output_student, output_ref, atol=1e-4, rtol=1e-5)

        # Test with small values
        Q = torch.randn(batch, num_heads, seq_len, d_k) * 0.01
        K = torch.randn(batch, num_heads, seq_len, d_k) * 0.01
        V = torch.randn(batch, num_heads, seq_len, d_k) * 0.01

        output_student, _ = attention(Q, K, V)
        output_ref = reference_attention(Q, K, V, training=False)

        assert torch.allclose(output_student, output_ref, atol=1e-4, rtol=1e-5)


class TestFallbackLogic:
    """Test backend detection, selection, and fallback (25 points)."""

    def test_backend_detection_structure(self):
        """Test backend detection returns correct structure (5 points)."""
        backends = FlashAttentionCompat.check_backend_availability()

        # Check all required backends are reported
        assert 'flash' in backends
        assert 'sdpa' in backends
        assert 'standard' in backends

        # Each should have (bool, str) tuple
        for name, (available, reason) in backends.items():
            assert isinstance(available, bool)
            assert isinstance(reason, str)
            assert len(reason) > 0

    def test_standard_always_available(self):
        """Test standard backend is always available (5 points)."""
        backends = FlashAttentionCompat.check_backend_availability()

        assert backends['standard'][0] is True
        assert 'available' in backends['standard'][1].lower()

    def test_forced_backend_respected(self):
        """Test forced backend is used when specified (5 points)."""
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

    def test_automatic_backend_selection(self):
        """Test automatic backend selection chooses valid backend (5 points)."""
        attention = FlashAttentionCompat(dropout=0.0)
        attention.eval()

        batch, num_heads, seq_len, d_k = 2, 4, 8, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        output, metadata = attention(Q, K, V)

        # Should select a valid backend
        assert isinstance(metadata['backend'], AttentionBackend)
        # Should be one of the available backends
        backends = FlashAttentionCompat.check_backend_availability()
        selected = metadata['backend'].value
        assert backends[selected][0] is True

    def test_fallback_on_failure(self):
        """Test graceful fallback when backend fails (5 points)."""
        # This tests that even if primary backend fails, standard works
        attention = FlashAttentionCompat(dropout=0.0)
        attention.eval()

        batch, num_heads, seq_len, d_k = 2, 4, 8, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        # Should not raise, should fall back to standard if needed
        output, metadata = attention(Q, K, V)

        assert output.shape == (batch, num_heads, seq_len, d_k)
        assert 'backend' in metadata


class TestMaskConsistency:
    """Test mask semantics consistency across backends (20 points)."""

    def test_causal_mask_correctness(self):
        """Test causal mask matches reference (7 points)."""
        torch.manual_seed(42)
        attention = FlashAttentionCompat(dropout=0.0)
        attention.eval()

        batch, num_heads, seq_len, d_k = 4, 8, 32, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        output_student, _ = attention(Q, K, V, is_causal=True)
        output_ref = reference_attention(Q, K, V, is_causal=True, training=False)

        assert torch.allclose(output_student, output_ref, atol=1e-4, rtol=1e-5)

    def test_padding_mask_correctness(self):
        """Test padding mask matches reference (7 points)."""
        torch.manual_seed(123)
        attention = FlashAttentionCompat(dropout=0.0)
        attention.eval()

        batch, num_heads, seq_len_q, seq_len_k, d_k = 4, 8, 20, 25, 64
        Q = torch.randn(batch, num_heads, seq_len_q, d_k)
        K = torch.randn(batch, num_heads, seq_len_k, d_k)
        V = torch.randn(batch, num_heads, seq_len_k, d_k)

        # Complex padding mask
        attn_mask = torch.zeros(seq_len_q, seq_len_k)
        attn_mask[0, 20:] = float('-inf')
        attn_mask[1:3, 22:] = float('-inf')
        attn_mask[5:8, 18:] = float('-inf')

        output_student, _ = attention(Q, K, V, attn_mask=attn_mask)
        output_ref = reference_attention(Q, K, V, attn_mask=attn_mask, training=False)

        assert torch.allclose(output_student, output_ref, atol=1e-4, rtol=1e-5)

    def test_combined_masks_correctness(self):
        """Test combined causal and padding masks (6 points)."""
        torch.manual_seed(456)
        attention = FlashAttentionCompat(dropout=0.0)
        attention.eval()

        batch, num_heads, seq_len, d_k = 4, 8, 24, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        # Padding mask
        attn_mask = torch.zeros(seq_len, seq_len)
        attn_mask[:, -5:] = float('-inf')

        output_student, _ = attention(Q, K, V, attn_mask=attn_mask, is_causal=True)
        output_ref = reference_attention(
            Q, K, V, attn_mask=attn_mask, is_causal=True, training=False
        )

        assert torch.allclose(output_student, output_ref, atol=1e-4, rtol=1e-5)


class TestEdgeCases:
    """Test edge cases and robustness (15 points)."""

    def test_single_token_sequence(self):
        """Test with sequence length = 1 (3 points)."""
        torch.manual_seed(42)
        attention = FlashAttentionCompat(dropout=0.0)
        attention.eval()

        batch, num_heads, seq_len, d_k = 2, 4, 1, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        output_student, _ = attention(Q, K, V)
        output_ref = reference_attention(Q, K, V, training=False)

        assert torch.allclose(output_student, output_ref, atol=1e-4, rtol=1e-5)

    def test_very_long_sequence(self):
        """Test with very long sequences (3 points)."""
        torch.manual_seed(42)
        attention = FlashAttentionCompat(dropout=0.0)
        attention.eval()

        batch, num_heads, seq_len, d_k = 1, 2, 256, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        output_student, _ = attention(Q, K, V)
        output_ref = reference_attention(Q, K, V, training=False)

        assert torch.allclose(output_student, output_ref, atol=1e-4, rtol=1e-5)

    def test_fully_masked_row(self):
        """Test when entire row is masked (3 points)."""
        torch.manual_seed(42)
        attention = FlashAttentionCompat(dropout=0.0)
        attention.eval()

        batch, num_heads, seq_len, d_k = 1, 1, 5, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        # Mask entire second row
        attn_mask = torch.zeros(seq_len, seq_len)
        attn_mask[1, :] = float('-inf')

        output_student, _ = attention(Q, K, V, attn_mask=attn_mask)
        output_ref = reference_attention(Q, K, V, attn_mask=attn_mask, training=False)

        assert torch.allclose(output_student, output_ref, atol=1e-4, rtol=1e-5)

    def test_minimal_dimensions(self):
        """Test with minimal dimensions (3 points)."""
        torch.manual_seed(42)
        attention = FlashAttentionCompat(dropout=0.0)
        attention.eval()

        batch, num_heads, seq_len, d_k = 1, 1, 2, 16
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        output_student, _ = attention(Q, K, V)
        output_ref = reference_attention(Q, K, V, training=False)

        assert torch.allclose(output_student, output_ref, atol=1e-4, rtol=1e-5)

    def test_consistency_across_backends(self):
        """Test consistency when forcing different backends (3 points)."""
        torch.manual_seed(42)
        batch, num_heads, seq_len, d_k = 2, 4, 16, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        # Get standard output
        attention_std = FlashAttentionCompat(
            dropout=0.0,
            force_backend=AttentionBackend.STANDARD
        )
        attention_std.eval()
        output_std, _ = attention_std(Q, K, V)

        # Compare with automatic selection
        attention_auto = FlashAttentionCompat(dropout=0.0)
        attention_auto.eval()
        output_auto, _ = attention_auto(Q, K, V)

        # Should be consistent
        assert torch.allclose(output_auto, output_std, atol=1e-4, rtol=1e-5)

        # If SDPA is available, test it too
        backends = FlashAttentionCompat.check_backend_availability()
        if backends['sdpa'][0]:
            attention_sdpa = FlashAttentionCompat(
                dropout=0.0,
                force_backend=AttentionBackend.PYTORCH_SDPA
            )
            attention_sdpa.eval()
            output_sdpa, _ = attention_sdpa(Q, K, V)

            assert torch.allclose(output_sdpa, output_std, atol=1e-4, rtol=1e-5)


def run_grading():
    """
    Run all tests and calculate grade.

    Grade breakdown:
    - Correctness: 40 points
    - Fallback logic: 25 points
    - Mask consistency: 20 points
    - Edge cases: 15 points

    Total: 100 points
    """
    results = {
        "correctness": 0,
        "fallback_logic": 0,
        "mask_consistency": 0,
        "edge_cases": 0,
        "total": 0
    }

    # Test correctness (40 points)
    try:
        test_class = TestCorrectness()
        test_class.test_basic_correctness_small()
        results["correctness"] += 10
    except Exception as e:
        print(f"Failed test_basic_correctness_small: {e}")

    try:
        test_class.test_basic_correctness_large()
        results["correctness"] += 10
    except Exception as e:
        print(f"Failed test_basic_correctness_large: {e}")

    try:
        test_class.test_correctness_different_dimensions()
        results["correctness"] += 10
    except Exception as e:
        print(f"Failed test_correctness_different_dimensions: {e}")

    try:
        test_class.test_correctness_extreme_values()
        results["correctness"] += 10
    except Exception as e:
        print(f"Failed test_correctness_extreme_values: {e}")

    # Test fallback logic (25 points)
    try:
        test_class = TestFallbackLogic()
        test_class.test_backend_detection_structure()
        results["fallback_logic"] += 5
    except Exception as e:
        print(f"Failed test_backend_detection_structure: {e}")

    try:
        test_class.test_standard_always_available()
        results["fallback_logic"] += 5
    except Exception as e:
        print(f"Failed test_standard_always_available: {e}")

    try:
        test_class.test_forced_backend_respected()
        results["fallback_logic"] += 5
    except Exception as e:
        print(f"Failed test_forced_backend_respected: {e}")

    try:
        test_class.test_automatic_backend_selection()
        results["fallback_logic"] += 5
    except Exception as e:
        print(f"Failed test_automatic_backend_selection: {e}")

    try:
        test_class.test_fallback_on_failure()
        results["fallback_logic"] += 5
    except Exception as e:
        print(f"Failed test_fallback_on_failure: {e}")

    # Test mask consistency (20 points)
    try:
        test_class = TestMaskConsistency()
        test_class.test_causal_mask_correctness()
        results["mask_consistency"] += 7
    except Exception as e:
        print(f"Failed test_causal_mask_correctness: {e}")

    try:
        test_class.test_padding_mask_correctness()
        results["mask_consistency"] += 7
    except Exception as e:
        print(f"Failed test_padding_mask_correctness: {e}")

    try:
        test_class.test_combined_masks_correctness()
        results["mask_consistency"] += 6
    except Exception as e:
        print(f"Failed test_combined_masks_correctness: {e}")

    # Test edge cases (15 points)
    try:
        test_class = TestEdgeCases()
        test_class.test_single_token_sequence()
        results["edge_cases"] += 3
    except Exception as e:
        print(f"Failed test_single_token_sequence: {e}")

    try:
        test_class.test_very_long_sequence()
        results["edge_cases"] += 3
    except Exception as e:
        print(f"Failed test_very_long_sequence: {e}")

    try:
        test_class.test_fully_masked_row()
        results["edge_cases"] += 3
    except Exception as e:
        print(f"Failed test_fully_masked_row: {e}")

    try:
        test_class.test_minimal_dimensions()
        results["edge_cases"] += 3
    except Exception as e:
        print(f"Failed test_minimal_dimensions: {e}")

    try:
        test_class.test_consistency_across_backends()
        results["edge_cases"] += 3
    except Exception as e:
        print(f"Failed test_consistency_across_backends: {e}")

    # Calculate total
    results["total"] = sum([
        results["correctness"],
        results["fallback_logic"],
        results["mask_consistency"],
        results["edge_cases"]
    ])

    print("\n" + "="*50)
    print("GRADING RESULTS")
    print("="*50)
    print(f"Correctness: {results['correctness']}/40")
    print(f"Fallback Logic: {results['fallback_logic']}/25")
    print(f"Mask Consistency: {results['mask_consistency']}/20")
    print(f"Edge Cases: {results['edge_cases']}/15")
    print("-"*50)
    print(f"TOTAL: {results['total']}/100")
    print("="*50)

    return results


if __name__ == "__main__":
    run_grading()
