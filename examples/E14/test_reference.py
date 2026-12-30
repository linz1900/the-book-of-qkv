"""
Private evaluation script for E14: Scaled Dot-Product Attention

This script tests numerical accuracy against PyTorch's reference implementation
and covers comprehensive edge cases not visible to students.

Grading Criteria:
- Numerical accuracy (atol=1e-5): 40 points
- Correct masking behavior: 30 points
- Dropout implementation: 15 points
- Edge case handling: 15 points

Total: 100 points
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pytest
from solution import ScaledDotProductAttention, scaled_dot_product_attention


def pytorch_reference_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    training: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    PyTorch reference implementation of scaled dot-product attention.
    This is the ground truth for numerical comparison.
    """
    batch_size, num_heads, seq_len_q, d_k = query.shape
    seq_len_k = key.shape[2]

    # Compute attention scores
    attn_scores = torch.matmul(query, key.transpose(-2, -1)) / (d_k ** 0.5)

    # Apply masks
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

    return output, attn_weights


class TestNumericalAccuracy:
    """Test numerical accuracy against PyTorch reference (40 points)."""

    def test_basic_accuracy_small(self):
        """Test numerical accuracy on small tensors (10 points)."""
        torch.manual_seed(42)
        attention = ScaledDotProductAttention(dropout=0.0)
        attention.eval()

        batch, num_heads, seq_len, d_k = 2, 4, 8, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        output_student, weights_student = attention(Q, K, V)
        output_ref, weights_ref = pytorch_reference_attention(Q, K, V, training=False)

        assert torch.allclose(output_student, output_ref, atol=1e-5), \
            f"Output mismatch: max diff = {(output_student - output_ref).abs().max()}"
        assert torch.allclose(weights_student, weights_ref, atol=1e-5), \
            f"Weights mismatch: max diff = {(weights_student - weights_ref).abs().max()}"

    def test_basic_accuracy_large(self):
        """Test numerical accuracy on larger tensors (10 points)."""
        torch.manual_seed(123)
        attention = ScaledDotProductAttention(dropout=0.0)
        attention.eval()

        batch, num_heads, seq_len, d_k = 8, 12, 128, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        output_student, weights_student = attention(Q, K, V)
        output_ref, weights_ref = pytorch_reference_attention(Q, K, V, training=False)

        assert torch.allclose(output_student, output_ref, atol=1e-5)
        assert torch.allclose(weights_student, weights_ref, atol=1e-5)

    def test_accuracy_different_dimensions(self):
        """Test accuracy with different Q/K lengths and d_v (10 points)."""
        torch.manual_seed(456)
        attention = ScaledDotProductAttention(dropout=0.0)
        attention.eval()

        batch, num_heads = 4, 8
        seq_len_q, seq_len_k = 32, 48
        d_k, d_v = 64, 128

        Q = torch.randn(batch, num_heads, seq_len_q, d_k)
        K = torch.randn(batch, num_heads, seq_len_k, d_k)
        V = torch.randn(batch, num_heads, seq_len_k, d_v)

        output_student, weights_student = attention(Q, K, V)
        output_ref, weights_ref = pytorch_reference_attention(Q, K, V, training=False)

        assert torch.allclose(output_student, output_ref, atol=1e-5)
        assert torch.allclose(weights_student, weights_ref, atol=1e-5)

    def test_accuracy_extreme_values(self):
        """Test accuracy with extreme input values (10 points)."""
        torch.manual_seed(789)
        attention = ScaledDotProductAttention(dropout=0.0)
        attention.eval()

        batch, num_heads, seq_len, d_k = 2, 4, 16, 64

        # Test with large values
        Q = torch.randn(batch, num_heads, seq_len, d_k) * 10
        K = torch.randn(batch, num_heads, seq_len, d_k) * 10
        V = torch.randn(batch, num_heads, seq_len, d_k) * 10

        output_student, weights_student = attention(Q, K, V)
        output_ref, weights_ref = pytorch_reference_attention(Q, K, V, training=False)

        assert torch.allclose(output_student, output_ref, atol=1e-5)
        assert torch.allclose(weights_student, weights_ref, atol=1e-5)

        # Test with small values
        Q = torch.randn(batch, num_heads, seq_len, d_k) * 0.01
        K = torch.randn(batch, num_heads, seq_len, d_k) * 0.01
        V = torch.randn(batch, num_heads, seq_len, d_k) * 0.01

        output_student, weights_student = attention(Q, K, V)
        output_ref, weights_ref = pytorch_reference_attention(Q, K, V, training=False)

        assert torch.allclose(output_student, output_ref, atol=1e-5)
        assert torch.allclose(weights_student, weights_ref, atol=1e-5)


class TestMaskingAccuracy:
    """Test masking behavior accuracy (30 points)."""

    def test_causal_mask_accuracy(self):
        """Test causal mask matches reference (10 points)."""
        torch.manual_seed(42)
        attention = ScaledDotProductAttention(dropout=0.0)
        attention.eval()

        batch, num_heads, seq_len, d_k = 4, 8, 32, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        output_student, weights_student = attention(Q, K, V, is_causal=True)
        output_ref, weights_ref = pytorch_reference_attention(Q, K, V, is_causal=True, training=False)

        assert torch.allclose(output_student, output_ref, atol=1e-5)
        assert torch.allclose(weights_student, weights_ref, atol=1e-5)

    def test_padding_mask_accuracy(self):
        """Test padding mask matches reference (10 points)."""
        torch.manual_seed(123)
        attention = ScaledDotProductAttention(dropout=0.0)
        attention.eval()

        batch, num_heads, seq_len_q, seq_len_k, d_k = 4, 8, 20, 25, 64
        Q = torch.randn(batch, num_heads, seq_len_q, d_k)
        K = torch.randn(batch, num_heads, seq_len_k, d_k)
        V = torch.randn(batch, num_heads, seq_len_k, d_k)

        # Create complex padding mask
        attn_mask = torch.zeros(seq_len_q, seq_len_k)
        # Mask different positions for different queries
        attn_mask[0, 20:] = float('-inf')
        attn_mask[1, 22:] = float('-inf')
        attn_mask[2:5, 18:] = float('-inf')

        output_student, weights_student = attention(Q, K, V, attn_mask=attn_mask)
        output_ref, weights_ref = pytorch_reference_attention(Q, K, V, attn_mask=attn_mask, training=False)

        assert torch.allclose(output_student, output_ref, atol=1e-5)
        assert torch.allclose(weights_student, weights_ref, atol=1e-5)

    def test_combined_masks_accuracy(self):
        """Test combined causal and padding masks (10 points)."""
        torch.manual_seed(456)
        attention = ScaledDotProductAttention(dropout=0.0)
        attention.eval()

        batch, num_heads, seq_len, d_k = 4, 8, 24, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        # Padding mask
        attn_mask = torch.zeros(seq_len, seq_len)
        attn_mask[:, -5:] = float('-inf')

        output_student, weights_student = attention(Q, K, V, attn_mask=attn_mask, is_causal=True)
        output_ref, weights_ref = pytorch_reference_attention(Q, K, V, attn_mask=attn_mask, is_causal=True, training=False)

        assert torch.allclose(output_student, output_ref, atol=1e-5)
        assert torch.allclose(weights_student, weights_ref, atol=1e-5)


class TestDropoutImplementation:
    """Test dropout implementation (15 points)."""

    def test_dropout_reproducibility(self):
        """Test dropout is reproducible with same seed (5 points)."""
        batch, num_heads, seq_len, d_k = 2, 4, 8, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        # Same seed should give same results
        torch.manual_seed(42)
        attention1 = ScaledDotProductAttention(dropout=0.3)
        attention1.train()
        output1, _ = attention1(Q, K, V)

        torch.manual_seed(42)
        attention2 = ScaledDotProductAttention(dropout=0.3)
        attention2.train()
        output2, _ = attention2(Q, K, V)

        assert torch.allclose(output1, output2, atol=1e-6)

    def test_dropout_affects_output(self):
        """Test dropout changes output in training mode (5 points)."""
        torch.manual_seed(42)
        attention = ScaledDotProductAttention(dropout=0.5)
        attention.train()

        batch, num_heads, seq_len, d_k = 4, 8, 16, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        outputs = []
        for _ in range(5):
            output, _ = attention(Q, K, V)
            outputs.append(output)

        # All outputs should be different due to dropout
        for i in range(len(outputs)):
            for j in range(i + 1, len(outputs)):
                assert not torch.allclose(outputs[i], outputs[j], atol=1e-5)

    def test_dropout_zero_in_eval(self):
        """Test no dropout in eval mode (5 points)."""
        attention = ScaledDotProductAttention(dropout=0.5)
        attention.eval()

        batch, num_heads, seq_len, d_k = 2, 4, 8, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        # Multiple runs should give identical results
        outputs = [attention(Q, K, V)[0] for _ in range(3)]

        for i in range(len(outputs) - 1):
            assert torch.allclose(outputs[i], outputs[i + 1], atol=1e-6)


class TestEdgeCases:
    """Test edge cases and robustness (15 points)."""

    def test_single_token_sequence(self):
        """Test with sequence length = 1 (3 points)."""
        torch.manual_seed(42)
        attention = ScaledDotProductAttention(dropout=0.0)
        attention.eval()

        batch, num_heads, seq_len, d_k = 2, 4, 1, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        output_student, weights_student = attention(Q, K, V)
        output_ref, weights_ref = pytorch_reference_attention(Q, K, V, training=False)

        assert torch.allclose(output_student, output_ref, atol=1e-5)
        assert torch.allclose(weights_student, torch.ones_like(weights_student))

    def test_very_long_sequence(self):
        """Test with very long sequences (3 points)."""
        torch.manual_seed(42)
        attention = ScaledDotProductAttention(dropout=0.0)
        attention.eval()

        batch, num_heads, seq_len, d_k = 1, 2, 512, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        output_student, weights_student = attention(Q, K, V)
        output_ref, weights_ref = pytorch_reference_attention(Q, K, V, training=False)

        assert torch.allclose(output_student, output_ref, atol=1e-5)

    def test_fully_masked_row(self):
        """Test when entire row is masked (3 points)."""
        torch.manual_seed(42)
        attention = ScaledDotProductAttention(dropout=0.0)
        attention.eval()

        batch, num_heads, seq_len, d_k = 1, 1, 5, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        # Mask entire second row
        attn_mask = torch.zeros(seq_len, seq_len)
        attn_mask[1, :] = float('-inf')

        output_student, weights_student = attention(Q, K, V, attn_mask=attn_mask)

        # Second row of weights should be all zeros
        assert torch.allclose(weights_student[0, 0, 1, :], torch.zeros(seq_len), atol=1e-6)

        # Output for second position should be zero (no contribution)
        assert torch.allclose(output_student[0, 0, 1, :], torch.zeros(d_k), atol=1e-6)

    def test_minimal_dimensions(self):
        """Test with minimal dimensions (3 points)."""
        torch.manual_seed(42)
        attention = ScaledDotProductAttention(dropout=0.0)
        attention.eval()

        batch, num_heads, seq_len, d_k = 1, 1, 2, 16
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        output_student, weights_student = attention(Q, K, V)
        output_ref, weights_ref = pytorch_reference_attention(Q, K, V, training=False)

        assert torch.allclose(output_student, output_ref, atol=1e-5)
        assert torch.allclose(weights_student, weights_ref, atol=1e-5)

    def test_broadcasting_mask(self):
        """Test mask broadcasting works correctly (3 points)."""
        torch.manual_seed(42)
        attention = ScaledDotProductAttention(dropout=0.0)
        attention.eval()

        batch, num_heads, seq_len, d_k = 4, 8, 10, 64
        Q = torch.randn(batch, num_heads, seq_len, d_k)
        K = torch.randn(batch, num_heads, seq_len, d_k)
        V = torch.randn(batch, num_heads, seq_len, d_k)

        # Use 2D mask that should broadcast
        attn_mask = torch.zeros(seq_len, seq_len)
        attn_mask[:, -3:] = float('-inf')

        output_student, weights_student = attention(Q, K, V, attn_mask=attn_mask)
        output_ref, weights_ref = pytorch_reference_attention(Q, K, V, attn_mask=attn_mask, training=False)

        assert torch.allclose(output_student, output_ref, atol=1e-5)
        assert torch.allclose(weights_student, weights_ref, atol=1e-5)


def run_grading():
    """
    Run all tests and calculate grade.

    Grade breakdown:
    - Numerical accuracy: 40 points
    - Masking accuracy: 30 points
    - Dropout implementation: 15 points
    - Edge cases: 15 points

    Total: 100 points
    """
    results = {
        "numerical_accuracy": 0,
        "masking": 0,
        "dropout": 0,
        "edge_cases": 0,
        "total": 0
    }

    # Test numerical accuracy (40 points)
    try:
        test_class = TestNumericalAccuracy()
        test_class.test_basic_accuracy_small()
        results["numerical_accuracy"] += 10
    except Exception as e:
        print(f"Failed test_basic_accuracy_small: {e}")

    try:
        test_class.test_basic_accuracy_large()
        results["numerical_accuracy"] += 10
    except Exception as e:
        print(f"Failed test_basic_accuracy_large: {e}")

    try:
        test_class.test_accuracy_different_dimensions()
        results["numerical_accuracy"] += 10
    except Exception as e:
        print(f"Failed test_accuracy_different_dimensions: {e}")

    try:
        test_class.test_accuracy_extreme_values()
        results["numerical_accuracy"] += 10
    except Exception as e:
        print(f"Failed test_accuracy_extreme_values: {e}")

    # Test masking (30 points)
    try:
        test_class = TestMaskingAccuracy()
        test_class.test_causal_mask_accuracy()
        results["masking"] += 10
    except Exception as e:
        print(f"Failed test_causal_mask_accuracy: {e}")

    try:
        test_class.test_padding_mask_accuracy()
        results["masking"] += 10
    except Exception as e:
        print(f"Failed test_padding_mask_accuracy: {e}")

    try:
        test_class.test_combined_masks_accuracy()
        results["masking"] += 10
    except Exception as e:
        print(f"Failed test_combined_masks_accuracy: {e}")

    # Test dropout (15 points)
    try:
        test_class = TestDropoutImplementation()
        test_class.test_dropout_reproducibility()
        results["dropout"] += 5
    except Exception as e:
        print(f"Failed test_dropout_reproducibility: {e}")

    try:
        test_class.test_dropout_affects_output()
        results["dropout"] += 5
    except Exception as e:
        print(f"Failed test_dropout_affects_output: {e}")

    try:
        test_class.test_dropout_zero_in_eval()
        results["dropout"] += 5
    except Exception as e:
        print(f"Failed test_dropout_zero_in_eval: {e}")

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
        test_class.test_broadcasting_mask()
        results["edge_cases"] += 3
    except Exception as e:
        print(f"Failed test_broadcasting_mask: {e}")

    # Calculate total
    results["total"] = sum([
        results["numerical_accuracy"],
        results["masking"],
        results["dropout"],
        results["edge_cases"]
    ])

    print("\n" + "="*50)
    print("GRADING RESULTS")
    print("="*50)
    print(f"Numerical Accuracy: {results['numerical_accuracy']}/40")
    print(f"Masking: {results['masking']}/30")
    print(f"Dropout: {results['dropout']}/15")
    print(f"Edge Cases: {results['edge_cases']}/15")
    print("-"*50)
    print(f"TOTAL: {results['total']}/100")
    print("="*50)

    return results


if __name__ == "__main__":
    run_grading()
