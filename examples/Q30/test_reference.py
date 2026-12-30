import torch
import pytest
import math
from solution import apply_rotary_pos_emb


class TestRoPEPrivate:
    """Private test cases for comprehensive evaluation."""

    def test_mathematical_correctness_explicit(self):
        """
        Test mathematical correctness by manually computing expected rotation
        for a simple case.
        """
        batch_size, num_heads, seq_len, head_dim = 1, 1, 1, 4
        base = 10000

        # Simple input: [1, 2, 3, 4] at position 0
        q = torch.tensor([[[[1.0, 2.0, 3.0, 4.0]]]])
        k = torch.tensor([[[[5.0, 6.0, 7.0, 8.0]]]])
        position_ids = torch.tensor([[0]])

        q_rot, k_rot = apply_rotary_pos_emb(q, k, position_ids, base=base)

        # Manually compute expected values
        # θ_0 = base^(-0/4) = 1
        # θ_1 = base^(-2/4) = base^(-0.5) = 1/100
        theta_0 = 1.0
        theta_1 = 1.0 / math.sqrt(base)

        # Position m = 0, so m*θ = 0
        # cos(0) = 1, sin(0) = 0
        # Rotation at position 0: q_out = q * 1 - 0 = q

        # For position 0, rotation should give identity (approximately)
        cos_0 = math.cos(0 * theta_0)
        sin_0 = math.sin(0 * theta_0)
        cos_1 = math.cos(0 * theta_1)
        sin_1 = math.sin(0 * theta_1)

        # All should be cos=1, sin=0
        q_expected = q.clone()  # At position 0, minimal rotation

        assert torch.allclose(q_rot, q_expected, rtol=1e-5, atol=1e-6)

    def test_position_offset_mathematical_consistency(self):
        """
        Test that rotation at position p equals rotation computed with offset p.

        Mathematically: RoPE(x, pos=p) should equal RoPE(x, pos=0) rotated by angle p*θ
        """
        batch_size, num_heads, seq_len, head_dim = 1, 2, 1, 64

        q = torch.randn(batch_size, num_heads, seq_len, head_dim)
        k = torch.randn(batch_size, num_heads, seq_len, head_dim)

        # Compute rotation at position 10
        position_ids_10 = torch.tensor([[10]])
        q_rot_10, k_rot_10 = apply_rotary_pos_emb(q, k, position_ids_10)

        # Compute rotation at position 0
        position_ids_0 = torch.tensor([[0]])
        q_rot_0, k_rot_0 = apply_rotary_pos_emb(q, k, position_ids_0)

        # They should be different
        assert not torch.allclose(q_rot_0, q_rot_10, rtol=1e-4)

        # Verify norm preservation
        assert torch.allclose(
            torch.norm(q_rot_0, dim=-1),
            torch.norm(q_rot_10, dim=-1),
            rtol=1e-5
        )

    def test_relative_position_encoding_property(self):
        """
        Test that RoPE maintains relative position information.

        The dot product <RoPE(q, m), RoPE(k, n)> should only depend on (m - n).
        """
        batch_size, num_heads, head_dim = 1, 1, 32

        # Fixed query and key vectors
        q = torch.randn(batch_size, num_heads, 1, head_dim)
        k = torch.randn(batch_size, num_heads, 1, head_dim)

        # Test pairs with same relative distance
        # Pair 1: positions (0, 5) -> relative distance = 5
        q_rot_0, _ = apply_rotary_pos_emb(q, q, torch.tensor([[0]]))
        _, k_rot_5 = apply_rotary_pos_emb(k, k, torch.tensor([[5]]))
        dot_product_1 = (q_rot_0 * k_rot_5).sum()

        # Pair 2: positions (10, 15) -> relative distance = 5
        q_rot_10, _ = apply_rotary_pos_emb(q, q, torch.tensor([[10]]))
        _, k_rot_15 = apply_rotary_pos_emb(k, k, torch.tensor([[15]]))
        dot_product_2 = (q_rot_10 * k_rot_15).sum()

        # Dot products should be approximately equal (same relative distance)
        assert torch.allclose(dot_product_1, dot_product_2, rtol=1e-4, atol=1e-5), \
            "RoPE should preserve relative position information"

    def test_boundary_positions(self):
        """Test edge cases at position boundaries."""
        batch_size, num_heads, seq_len, head_dim = 1, 4, 1, 64
        max_seq_len = 2048

        q = torch.randn(batch_size, num_heads, seq_len, head_dim)
        k = torch.randn(batch_size, num_heads, seq_len, head_dim)

        # Test position 0
        q_rot_0, k_rot_0 = apply_rotary_pos_emb(
            q, k, torch.tensor([[0]]), max_seq_len=max_seq_len
        )

        # Test position max_seq_len - 1
        q_rot_max, k_rot_max = apply_rotary_pos_emb(
            q, k, torch.tensor([[max_seq_len - 1]]), max_seq_len=max_seq_len
        )

        # Both should succeed and produce different results
        assert not torch.allclose(q_rot_0, q_rot_max, rtol=1e-4)
        assert q_rot_0.shape == q.shape
        assert q_rot_max.shape == q.shape

    def test_incremental_generation_simulation(self):
        """
        Simulate realistic incremental generation with KV cache.

        Generate 10 tokens one by one, ensuring position encoding is correct.
        """
        num_heads, head_dim = 8, 64
        prompt_len = 20
        num_generated = 10

        # Process prompt
        q_prompt = torch.randn(1, num_heads, prompt_len, head_dim)
        k_prompt = torch.randn(1, num_heads, prompt_len, head_dim)
        position_ids_prompt = torch.arange(prompt_len).unsqueeze(0)

        q_rot_prompt, k_rot_prompt = apply_rotary_pos_emb(
            q_prompt, k_prompt, position_ids_prompt
        )

        # Store rotated keys in cache
        kv_cache = [k_rot_prompt]

        # Generate tokens incrementally
        for i in range(num_generated):
            current_pos = prompt_len + i

            q_new = torch.randn(1, num_heads, 1, head_dim)
            k_new = torch.randn(1, num_heads, 1, head_dim)
            position_ids_new = torch.tensor([[current_pos]])

            q_rot_new, k_rot_new = apply_rotary_pos_emb(
                q_new, k_new, position_ids_new
            )

            # Add to cache
            kv_cache.append(k_rot_new)

            # Verify shapes
            assert q_rot_new.shape == (1, num_heads, 1, head_dim)
            assert k_rot_new.shape == (1, num_heads, 1, head_dim)

        # Final cache should have prompt_len + num_generated keys
        final_cache = torch.cat(kv_cache, dim=2)
        assert final_cache.shape == (1, num_heads, prompt_len + num_generated, head_dim)

    def test_non_contiguous_positions(self):
        """Test with non-contiguous position_ids."""
        batch_size, num_heads, seq_len, head_dim = 1, 4, 4, 32

        q = torch.randn(batch_size, num_heads, seq_len, head_dim)
        k = torch.randn(batch_size, num_heads, seq_len, head_dim)

        # Non-contiguous positions: [1, 5, 10, 20]
        position_ids = torch.tensor([[1, 5, 10, 20]])

        q_rot, k_rot = apply_rotary_pos_emb(q, k, position_ids)

        assert q_rot.shape == q.shape
        assert k_rot.shape == k.shape

    def test_different_base_values(self):
        """Test with different base values for frequency computation."""
        batch_size, num_heads, seq_len, head_dim = 1, 2, 4, 32

        q = torch.randn(batch_size, num_heads, seq_len, head_dim)
        k = torch.randn(batch_size, num_heads, seq_len, head_dim)
        position_ids = torch.arange(seq_len).unsqueeze(0)

        # Test with different base values
        for base in [1000, 10000, 100000]:
            q_rot, k_rot = apply_rotary_pos_emb(q, k, position_ids, base=base)

            assert q_rot.shape == q.shape
            assert k_rot.shape == k.shape

            # Verify norm preservation
            assert torch.allclose(
                torch.norm(q, dim=-1),
                torch.norm(q_rot, dim=-1),
                rtol=1e-5, atol=1e-6
            )

    def test_numerical_stability_large_values(self):
        """Test numerical stability with large input values."""
        batch_size, num_heads, seq_len, head_dim = 1, 4, 8, 64

        # Large values
        q = torch.randn(batch_size, num_heads, seq_len, head_dim) * 100
        k = torch.randn(batch_size, num_heads, seq_len, head_dim) * 100
        position_ids = torch.arange(seq_len).unsqueeze(0)

        q_rot, k_rot = apply_rotary_pos_emb(q, k, position_ids)

        # Check for NaN or Inf
        assert not torch.isnan(q_rot).any(), "Output contains NaN"
        assert not torch.isinf(q_rot).any(), "Output contains Inf"
        assert not torch.isnan(k_rot).any(), "Output contains NaN"
        assert not torch.isinf(k_rot).any(), "Output contains Inf"

    def test_gradient_flow(self):
        """Test that gradients can flow through RoPE operation."""
        batch_size, num_heads, seq_len, head_dim = 1, 2, 4, 32

        q = torch.randn(batch_size, num_heads, seq_len, head_dim, requires_grad=True)
        k = torch.randn(batch_size, num_heads, seq_len, head_dim, requires_grad=True)
        position_ids = torch.arange(seq_len).unsqueeze(0)

        q_rot, k_rot = apply_rotary_pos_emb(q, k, position_ids)

        # Compute a simple loss
        loss = (q_rot.sum() + k_rot.sum())
        loss.backward()

        # Check gradients exist
        assert q.grad is not None, "Gradient should flow to query"
        assert k.grad is not None, "Gradient should flow to key"
        assert not torch.isnan(q.grad).any(), "Query gradient contains NaN"
        assert not torch.isnan(k.grad).any(), "Key gradient contains NaN"

    def test_batch_independence(self):
        """Test that different batch samples are processed independently."""
        batch_size, num_heads, seq_len, head_dim = 4, 4, 8, 64

        q = torch.randn(batch_size, num_heads, seq_len, head_dim)
        k = torch.randn(batch_size, num_heads, seq_len, head_dim)

        # Each batch has different position_ids
        position_ids = torch.stack([
            torch.arange(seq_len),
            torch.arange(10, 10 + seq_len),
            torch.arange(20, 20 + seq_len),
            torch.arange(30, 30 + seq_len),
        ])

        q_rot, k_rot = apply_rotary_pos_emb(q, k, position_ids)

        # Process each batch sample individually
        for i in range(batch_size):
            q_single = q[i:i+1]
            k_single = k[i:i+1]
            pos_single = position_ids[i:i+1]

            q_rot_single, k_rot_single = apply_rotary_pos_emb(q_single, k_single, pos_single)

            # Should match the batched result
            assert torch.allclose(q_rot[i:i+1], q_rot_single, rtol=1e-5, atol=1e-6)
            assert torch.allclose(k_rot[i:i+1], k_rot_single, rtol=1e-5, atol=1e-6)

    def test_zero_vectors(self):
        """Test behavior with zero input vectors."""
        batch_size, num_heads, seq_len, head_dim = 1, 2, 4, 32

        q = torch.zeros(batch_size, num_heads, seq_len, head_dim)
        k = torch.zeros(batch_size, num_heads, seq_len, head_dim)
        position_ids = torch.arange(seq_len).unsqueeze(0)

        q_rot, k_rot = apply_rotary_pos_emb(q, k, position_ids)

        # Rotating zero vectors should give zero vectors
        assert torch.allclose(q_rot, torch.zeros_like(q_rot), atol=1e-7)
        assert torch.allclose(k_rot, torch.zeros_like(k_rot), atol=1e-7)

    def test_very_long_sequence_offset(self):
        """Test with very long sequence positions."""
        batch_size, num_heads, seq_len, head_dim = 1, 4, 8, 64
        max_seq_len = 8192

        q = torch.randn(batch_size, num_heads, seq_len, head_dim)
        k = torch.randn(batch_size, num_heads, seq_len, head_dim)

        # Positions near the end of a very long context
        position_ids = torch.arange(8000, 8000 + seq_len).unsqueeze(0)

        q_rot, k_rot = apply_rotary_pos_emb(q, k, position_ids, max_seq_len=max_seq_len)

        assert q_rot.shape == q.shape
        assert k_rot.shape == k.shape
        assert not torch.isnan(q_rot).any()
        assert not torch.isinf(q_rot).any()

    def test_head_independence(self):
        """Test that different attention heads are processed independently."""
        batch_size, num_heads, seq_len, head_dim = 1, 8, 4, 64

        q = torch.randn(batch_size, num_heads, seq_len, head_dim)
        k = torch.randn(batch_size, num_heads, seq_len, head_dim)
        position_ids = torch.arange(seq_len).unsqueeze(0)

        q_rot, k_rot = apply_rotary_pos_emb(q, k, position_ids)

        # Process each head individually
        for h in range(num_heads):
            q_single_head = q[:, h:h+1]
            k_single_head = k[:, h:h+1]

            q_rot_single, k_rot_single = apply_rotary_pos_emb(
                q_single_head, k_single_head, position_ids
            )

            # Should match the multi-head result
            assert torch.allclose(q_rot[:, h:h+1], q_rot_single, rtol=1e-5, atol=1e-6)
            assert torch.allclose(k_rot[:, h:h+1], k_rot_single, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
