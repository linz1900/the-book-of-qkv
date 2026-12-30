import torch
import pytest
from solution import apply_rotary_pos_emb


class TestRoPEWithOffset:
    """Public test cases for RoPE with position offset."""

    def test_basic_functionality(self):
        """Test basic RoPE application with standard position_ids."""
        batch_size, num_heads, seq_len, head_dim = 2, 4, 8, 64

        q = torch.randn(batch_size, num_heads, seq_len, head_dim)
        k = torch.randn(batch_size, num_heads, seq_len, head_dim)
        position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)

        q_rot, k_rot = apply_rotary_pos_emb(q, k, position_ids)

        # Check output shapes
        assert q_rot.shape == q.shape, "Query output shape mismatch"
        assert k_rot.shape == k.shape, "Key output shape mismatch"

        # Check outputs are different from inputs (rotation applied)
        assert not torch.allclose(q, q_rot), "Query should be rotated"
        assert not torch.allclose(k, k_rot), "Key should be rotated"

    def test_position_offset_effect(self):
        """Test that different position_ids produce different rotations."""
        batch_size, num_heads, seq_len, head_dim = 1, 2, 4, 32

        q = torch.randn(batch_size, num_heads, seq_len, head_dim)
        k = torch.randn(batch_size, num_heads, seq_len, head_dim)

        # Case 1: position_ids = [0, 1, 2, 3]
        position_ids_1 = torch.arange(seq_len).unsqueeze(0)
        q_rot_1, k_rot_1 = apply_rotary_pos_emb(q, k, position_ids_1)

        # Case 2: position_ids = [10, 11, 12, 13]
        position_ids_2 = torch.arange(10, 10 + seq_len).unsqueeze(0)
        q_rot_2, k_rot_2 = apply_rotary_pos_emb(q, k, position_ids_2)

        # Different positions should produce different rotations
        assert not torch.allclose(q_rot_1, q_rot_2, rtol=1e-4), \
            "Different position_ids should produce different rotations"
        assert not torch.allclose(k_rot_1, k_rot_2, rtol=1e-4), \
            "Different position_ids should produce different rotations"

    def test_single_token_generation(self):
        """Test single token case (common in generation loop with KV cache)."""
        batch_size, num_heads, seq_len, head_dim = 1, 8, 1, 64

        q = torch.randn(batch_size, num_heads, seq_len, head_dim)
        k = torch.randn(batch_size, num_heads, seq_len, head_dim)

        # Simulate generating token at position 50
        position_ids = torch.tensor([[50]])

        q_rot, k_rot = apply_rotary_pos_emb(q, k, position_ids)

        assert q_rot.shape == (batch_size, num_heads, 1, head_dim)
        assert k_rot.shape == (batch_size, num_heads, 1, head_dim)

    def test_position_zero(self):
        """Test that position 0 works correctly."""
        batch_size, num_heads, seq_len, head_dim = 1, 4, 1, 32

        q = torch.randn(batch_size, num_heads, seq_len, head_dim)
        k = torch.randn(batch_size, num_heads, seq_len, head_dim)
        position_ids = torch.tensor([[0]])

        q_rot, k_rot = apply_rotary_pos_emb(q, k, position_ids)

        # Should still apply rotation (even though position is 0)
        assert q_rot.shape == q.shape
        assert k_rot.shape == k.shape

    def test_kv_cache_continuation_scenario(self):
        """
        Test realistic KV cache continuation scenario.

        Scenario:
        - First pass: process tokens [0, 1, 2, 3]
        - Second pass: generate token at position 4
        - Third pass: generate token at position 5
        """
        num_heads, head_dim = 4, 64

        # First pass: process prompt
        prompt_len = 4
        q_prompt = torch.randn(1, num_heads, prompt_len, head_dim)
        k_prompt = torch.randn(1, num_heads, prompt_len, head_dim)
        position_ids_prompt = torch.arange(prompt_len).unsqueeze(0)

        q_rot_prompt, k_rot_prompt = apply_rotary_pos_emb(
            q_prompt, k_prompt, position_ids_prompt
        )

        # Second pass: generate token at position 4
        q_new1 = torch.randn(1, num_heads, 1, head_dim)
        k_new1 = torch.randn(1, num_heads, 1, head_dim)
        position_ids_new1 = torch.tensor([[4]])

        q_rot_new1, k_rot_new1 = apply_rotary_pos_emb(
            q_new1, k_new1, position_ids_new1
        )

        # Third pass: generate token at position 5
        q_new2 = torch.randn(1, num_heads, 1, head_dim)
        k_new2 = torch.randn(1, num_heads, 1, head_dim)
        position_ids_new2 = torch.tensor([[5]])

        q_rot_new2, k_rot_new2 = apply_rotary_pos_emb(
            q_new2, k_new2, position_ids_new2
        )

        # Verify all outputs have correct shapes
        assert q_rot_prompt.shape == (1, num_heads, prompt_len, head_dim)
        assert q_rot_new1.shape == (1, num_heads, 1, head_dim)
        assert q_rot_new2.shape == (1, num_heads, 1, head_dim)

        # Verify different positions produce different rotations
        assert not torch.allclose(q_rot_new1, q_rot_new2, rtol=1e-4)

    def test_norm_preservation(self):
        """Test that RoPE preserves vector norms (rotation property)."""
        batch_size, num_heads, seq_len, head_dim = 1, 2, 4, 32

        q = torch.randn(batch_size, num_heads, seq_len, head_dim)
        k = torch.randn(batch_size, num_heads, seq_len, head_dim)
        position_ids = torch.arange(seq_len).unsqueeze(0)

        q_rot, k_rot = apply_rotary_pos_emb(q, k, position_ids)

        # Compute norms before and after rotation
        q_norm_before = torch.norm(q, dim=-1)
        q_norm_after = torch.norm(q_rot, dim=-1)
        k_norm_before = torch.norm(k, dim=-1)
        k_norm_after = torch.norm(k_rot, dim=-1)

        # Norms should be preserved (within numerical precision)
        assert torch.allclose(q_norm_before, q_norm_after, rtol=1e-5, atol=1e-6), \
            "RoPE should preserve query norms"
        assert torch.allclose(k_norm_before, k_norm_after, rtol=1e-5, atol=1e-6), \
            "RoPE should preserve key norms"

    def test_batch_variation(self):
        """Test that different samples in batch can have different position_ids."""
        batch_size, num_heads, seq_len, head_dim = 2, 4, 3, 32

        q = torch.randn(batch_size, num_heads, seq_len, head_dim)
        k = torch.randn(batch_size, num_heads, seq_len, head_dim)

        # Different position_ids for each batch
        position_ids = torch.tensor([
            [0, 1, 2],      # First sample
            [10, 11, 12]    # Second sample
        ])

        q_rot, k_rot = apply_rotary_pos_emb(q, k, position_ids)

        assert q_rot.shape == q.shape
        assert k_rot.shape == k.shape

        # First and second batch should have different rotations
        assert not torch.allclose(q_rot[0], q_rot[1], rtol=1e-4)

    def test_large_position_offset(self):
        """Test with large position offsets near max_seq_len."""
        batch_size, num_heads, seq_len, head_dim = 1, 4, 4, 64
        max_seq_len = 2048

        q = torch.randn(batch_size, num_heads, seq_len, head_dim)
        k = torch.randn(batch_size, num_heads, seq_len, head_dim)

        # Positions near the end of max_seq_len
        position_ids = torch.arange(2040, 2040 + seq_len).unsqueeze(0)

        q_rot, k_rot = apply_rotary_pos_emb(q, k, position_ids, max_seq_len=max_seq_len)

        assert q_rot.shape == q.shape
        assert k_rot.shape == k.shape

    def test_consistency_across_calls(self):
        """
        Test that applying RoPE separately to individual tokens gives same result
        as applying to concatenated sequence at corresponding positions.
        """
        num_heads, head_dim = 4, 32

        # Apply RoPE to tokens individually
        q1 = torch.randn(1, num_heads, 1, head_dim)
        k1 = torch.randn(1, num_heads, 1, head_dim)
        q_rot_1, k_rot_1 = apply_rotary_pos_emb(q1, k1, torch.tensor([[5]]))

        q2 = torch.randn(1, num_heads, 1, head_dim)
        k2 = torch.randn(1, num_heads, 1, head_dim)
        q_rot_2, k_rot_2 = apply_rotary_pos_emb(q2, k2, torch.tensor([[6]]))

        # Apply RoPE to concatenated sequence
        q_concat = torch.cat([q1, q2], dim=2)  # (1, num_heads, 2, head_dim)
        k_concat = torch.cat([k1, k2], dim=2)
        q_rot_concat, k_rot_concat = apply_rotary_pos_emb(
            q_concat, k_concat, torch.tensor([[5, 6]])
        )

        # Results should match
        assert torch.allclose(q_rot_1, q_rot_concat[:, :, 0:1, :], rtol=1e-5, atol=1e-6)
        assert torch.allclose(q_rot_2, q_rot_concat[:, :, 1:2, :], rtol=1e-5, atol=1e-6)
        assert torch.allclose(k_rot_1, k_rot_concat[:, :, 0:1, :], rtol=1e-5, atol=1e-6)
        assert torch.allclose(k_rot_2, k_rot_concat[:, :, 1:2, :], rtol=1e-5, atol=1e-6)

    def test_different_head_dims(self):
        """Test with different head dimensions."""
        batch_size, num_heads, seq_len = 1, 2, 4

        for head_dim in [32, 64, 128]:
            q = torch.randn(batch_size, num_heads, seq_len, head_dim)
            k = torch.randn(batch_size, num_heads, seq_len, head_dim)
            position_ids = torch.arange(seq_len).unsqueeze(0)

            q_rot, k_rot = apply_rotary_pos_emb(q, k, position_ids)

            assert q_rot.shape == (batch_size, num_heads, seq_len, head_dim)
            assert k_rot.shape == (batch_size, num_heads, seq_len, head_dim)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
