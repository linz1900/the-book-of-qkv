"""Public test cases for Dynamic RoPE"""

import torch
import pytest
from solution import DynamicRoPE


class TestBasicFunctionality:
    def test_initialization(self):
        """Test basic initialization"""
        rope = DynamicRoPE(head_dim=64, initial_max_seq_len=512)

        assert rope.head_dim == 64
        assert rope.get_current_max_length() == 512

    def test_apply_rope_within_initial_length(self):
        """Test RoPE application within initial cache"""
        rope = DynamicRoPE(head_dim=64, initial_max_seq_len=256)

        batch, num_heads, seq_len, head_dim = 2, 4, 16, 64
        q = torch.randn(batch, num_heads, seq_len, head_dim)
        k = torch.randn(batch, num_heads, seq_len, head_dim)
        position_ids = torch.randint(0, 100, (batch, seq_len))

        q_rot, k_rot = rope.apply_rope(q, k, position_ids)

        assert q_rot.shape == q.shape
        assert k_rot.shape == k.shape


class TestDynamicExtension:
    def test_automatic_extension(self):
        """Test that cache extends automatically when needed"""
        rope = DynamicRoPE(head_dim=64, initial_max_seq_len=128)

        initial_max = rope.get_current_max_length()
        assert initial_max == 128

        batch, num_heads, seq_len, head_dim = 2, 4, 8, 64
        q = torch.randn(batch, num_heads, seq_len, head_dim)
        k = torch.randn(batch, num_heads, seq_len, head_dim)

        # Use positions beyond initial range
        position_ids = torch.randint(200, 208, (batch, seq_len))
        q_rot, k_rot = rope.apply_rope(q, k, position_ids)

        new_max = rope.get_current_max_length()
        assert new_max > initial_max
        assert new_max >= 208

    def test_manual_extension(self):
        """Test manual cache extension"""
        rope = DynamicRoPE(head_dim=64, initial_max_seq_len=256)

        rope.extend_to_length(1024)
        assert rope.get_current_max_length() == 1024

    def test_extension_factor(self):
        """Test that extension uses specified factor"""
        rope = DynamicRoPE(head_dim=64, initial_max_seq_len=100, extension_factor=2.0)

        batch, num_heads, seq_len, head_dim = 1, 2, 4, 64
        q = torch.randn(batch, num_heads, seq_len, head_dim)
        k = torch.randn(batch, num_heads, seq_len, head_dim)

        # Trigger extension with position just beyond initial
        position_ids = torch.tensor([[101, 102, 103, 104]])
        q_rot, k_rot = rope.apply_rope(q, k, position_ids)

        # Should extend by factor of 2.0
        assert rope.get_current_max_length() >= 200


class TestKVCacheCompatibility:
    def test_existing_values_unchanged(self):
        """Test that existing cached values don't change after extension"""
        rope = DynamicRoPE(head_dim=64, initial_max_seq_len=256)

        # Get original values
        position_ids_orig = torch.tensor([[10, 50, 100, 200]])
        cos_orig = rope.cos_cached[position_ids_orig].clone()
        sin_orig = rope.sin_cached[position_ids_orig].clone()

        # Extend cache
        rope.extend_to_length(1024)

        # Check values are unchanged
        cos_after = rope.cos_cached[position_ids_orig]
        sin_after = rope.sin_cached[position_ids_orig]

        assert torch.allclose(cos_orig, cos_after)
        assert torch.allclose(sin_orig, sin_after)

    def test_incremental_extension(self):
        """Test that multiple extensions preserve earlier values"""
        rope = DynamicRoPE(head_dim=32, initial_max_seq_len=128)

        # Cache positions from initial state
        test_positions = torch.tensor([[0, 50, 100, 127]])
        original_cos = rope.cos_cached[test_positions].clone()

        # Multiple extensions
        rope.extend_to_length(256)
        rope.extend_to_length(512)
        rope.extend_to_length(1024)

        # Original positions should be unchanged
        current_cos = rope.cos_cached[test_positions]
        assert torch.allclose(original_cos, current_cos)


class TestCorrectness:
    def test_norm_preservation(self):
        """RoPE should preserve L2 norm after extension"""
        rope = DynamicRoPE(head_dim=64, initial_max_seq_len=128)

        # Extend cache
        rope.extend_to_length(512)

        batch, num_heads, seq_len, head_dim = 2, 4, 8, 64
        q = torch.randn(batch, num_heads, seq_len, head_dim)
        k = torch.randn(batch, num_heads, seq_len, head_dim)

        position_ids = torch.randint(400, 408, (batch, seq_len))
        q_rot, k_rot = rope.apply_rope(q, k, position_ids)

        assert torch.allclose(q.norm(), q_rot.norm(), atol=1e-5)

    def test_deterministic_output(self):
        """Same input should give same output after extension"""
        rope = DynamicRoPE(head_dim=64, initial_max_seq_len=128)

        batch, num_heads, seq_len, head_dim = 2, 4, 8, 64
        q = torch.randn(batch, num_heads, seq_len, head_dim)
        k = torch.randn(batch, num_heads, seq_len, head_dim)
        position_ids = torch.randint(200, 208, (batch, seq_len))

        q_rot1, k_rot1 = rope.apply_rope(q, k, position_ids)
        q_rot2, k_rot2 = rope.apply_rope(q, k, position_ids)

        assert torch.equal(q_rot1, q_rot2)


class TestErrorHandling:
    def test_invalid_extension_factor(self):
        """Test error for invalid extension factor"""
        with pytest.raises(ValueError):
            DynamicRoPE(head_dim=64, initial_max_seq_len=128, extension_factor=1.0)

        with pytest.raises(ValueError):
            DynamicRoPE(head_dim=64, initial_max_seq_len=128, extension_factor=5.0)

    def test_odd_head_dim(self):
        """Test error for odd head dimension"""
        with pytest.raises(ValueError):
            DynamicRoPE(head_dim=63, initial_max_seq_len=128)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
