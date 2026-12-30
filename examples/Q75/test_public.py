"""Public test cases for Layer-Wise RoPE"""

import torch
import pytest
from solution import LayerWiseRoPE


class TestBasicFunctionality:
    def test_initialization(self):
        """Test basic initialization"""
        rope = LayerWiseRoPE(
            head_dim=64,
            num_layers=4,
            rotary_pct_per_layer=[0.25, 0.5, 0.75, 1.0],
            max_seq_len=512,
        )
        assert rope.num_layers == 4
        assert rope.head_dim == 64

    def test_output_shapes(self):
        """Test output shapes match input shapes"""
        rope = LayerWiseRoPE(
            head_dim=64,
            num_layers=2,
            rotary_pct_per_layer=[0.5, 1.0],
            max_seq_len=128,
        )

        batch, num_heads, seq_len, head_dim = 2, 4, 16, 64
        q = torch.randn(batch, num_heads, seq_len, head_dim)
        k = torch.randn(batch, num_heads, seq_len, head_dim)

        q_rot, k_rot = rope.apply_rope_layer(q, k, layer_idx=0)

        assert q_rot.shape == q.shape
        assert k_rot.shape == k.shape

    def test_norm_preservation(self):
        """RoPE should preserve L2 norm"""
        rope = LayerWiseRoPE(
            head_dim=32,
            num_layers=1,
            rotary_pct_per_layer=[1.0],
            max_seq_len=64,
        )

        batch, num_heads, seq_len, head_dim = 1, 2, 8, 32
        q = torch.randn(batch, num_heads, seq_len, head_dim)
        k = torch.randn(batch, num_heads, seq_len, head_dim)

        q_rot, k_rot = rope.apply_rope_layer(q, k, layer_idx=0)

        assert torch.allclose(q.norm(), q_rot.norm(), atol=1e-5)
        assert torch.allclose(k.norm(), k_rot.norm(), atol=1e-5)


class TestVariableRotaryDimensions:
    def test_different_dims_per_layer(self):
        """Test that different layers use different rotary dimensions"""
        head_dim = 64
        rotary_pct_per_layer = [0.25, 0.5, 0.75, 1.0]

        rope = LayerWiseRoPE(
            head_dim=head_dim,
            num_layers=4,
            rotary_pct_per_layer=rotary_pct_per_layer,
            max_seq_len=128,
        )

        expected_dims = [16, 32, 48, 64]
        for layer_idx, expected_dim in enumerate(expected_dims):
            actual_dim = rope.get_rotary_dim(layer_idx)
            assert actual_dim == expected_dim

    def test_partial_rotary_passthrough(self):
        """Test that non-rotated dimensions pass through unchanged"""
        rope = LayerWiseRoPE(
            head_dim=64,
            num_layers=2,
            rotary_pct_per_layer=[0.5, 1.0],
            max_seq_len=128,
        )

        batch, num_heads, seq_len, head_dim = 2, 4, 16, 64
        q = torch.randn(batch, num_heads, seq_len, head_dim)
        k = torch.randn(batch, num_heads, seq_len, head_dim)

        # Layer 0 has 50% rotary
        q_rot, k_rot = rope.apply_rope_layer(q, k, layer_idx=0)

        rotary_dim = rope.get_rotary_dim(0)
        assert torch.allclose(q[..., rotary_dim:], q_rot[..., rotary_dim:])
        assert torch.allclose(k[..., rotary_dim:], k_rot[..., rotary_dim:])

    def test_full_rotary_all_changed(self):
        """Test that full rotary changes all dimensions"""
        rope = LayerWiseRoPE(
            head_dim=32,
            num_layers=1,
            rotary_pct_per_layer=[1.0],
            max_seq_len=64,
        )

        batch, num_heads, seq_len, head_dim = 2, 4, 8, 32
        q = torch.randn(batch, num_heads, seq_len, head_dim)
        k = torch.randn(batch, num_heads, seq_len, head_dim)

        q_rot, k_rot = rope.apply_rope_layer(q, k, layer_idx=0)

        # All dimensions should be changed
        assert not torch.allclose(q, q_rot)
        assert not torch.allclose(k, k_rot)


class TestMemoryEfficiency:
    def test_shared_base_frequencies(self):
        """Test that base frequencies are shared across layers"""
        rope = LayerWiseRoPE(
            head_dim=64,
            num_layers=4,
            rotary_pct_per_layer=[0.5, 0.5, 1.0, 1.0],
            max_seq_len=256,
        )

        # Should only cache up to max rotary dim
        max_rotary_dim = max(rope.rotary_dims)
        expected_shape = (256, max_rotary_dim // 2)

        assert rope.cos_cached.shape == expected_shape
        assert rope.sin_cached.shape == expected_shape

    def test_deterministic_across_layers(self):
        """Same layer should produce same output for same input"""
        rope = LayerWiseRoPE(
            head_dim=64,
            num_layers=3,
            rotary_pct_per_layer=[0.5, 0.75, 1.0],
            max_seq_len=128,
        )

        batch, num_heads, seq_len, head_dim = 2, 4, 16, 64
        q = torch.randn(batch, num_heads, seq_len, head_dim)
        k = torch.randn(batch, num_heads, seq_len, head_dim)

        q_rot1, k_rot1 = rope.apply_rope_layer(q, k, layer_idx=1)
        q_rot2, k_rot2 = rope.apply_rope_layer(q, k, layer_idx=1)

        assert torch.equal(q_rot1, q_rot2)
        assert torch.equal(k_rot1, k_rot2)


class TestPositionIDs:
    def test_custom_position_ids(self):
        """Test with custom position IDs"""
        rope = LayerWiseRoPE(
            head_dim=32,
            num_layers=2,
            rotary_pct_per_layer=[0.5, 1.0],
            max_seq_len=128,
        )

        batch, num_heads, seq_len, head_dim = 1, 2, 8, 32
        q = torch.randn(batch, num_heads, seq_len, head_dim)
        k = torch.randn(batch, num_heads, seq_len, head_dim)

        position_ids = torch.arange(10, 10 + seq_len).unsqueeze(0)
        q_rot, k_rot = rope.apply_rope_layer(q, k, layer_idx=0, position_ids=position_ids)

        assert q_rot.shape == q.shape

    def test_standard_vs_custom_positions(self):
        """Test standard positions match custom sequential positions"""
        rope = LayerWiseRoPE(
            head_dim=32,
            num_layers=1,
            rotary_pct_per_layer=[1.0],
            max_seq_len=64,
        )

        batch, num_heads, seq_len, head_dim = 2, 4, 8, 32
        q = torch.randn(batch, num_heads, seq_len, head_dim)
        k = torch.randn(batch, num_heads, seq_len, head_dim)

        q_rot1, k_rot1 = rope.apply_rope_layer(q, k, layer_idx=0)

        position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch, -1)
        q_rot2, k_rot2 = rope.apply_rope_layer(q, k, layer_idx=0, position_ids=position_ids)

        assert torch.allclose(q_rot1, q_rot2, atol=1e-6)


class TestErrorHandling:
    def test_invalid_layer_count_mismatch(self):
        """Test error when rotary_pct list length doesn't match num_layers"""
        with pytest.raises(ValueError):
            LayerWiseRoPE(
                head_dim=64,
                num_layers=4,
                rotary_pct_per_layer=[0.5, 1.0],  # Only 2 values
                max_seq_len=128,
            )

    def test_invalid_rotary_pct_zero(self):
        """Test error when rotary_pct is 0 or negative"""
        with pytest.raises(ValueError):
            LayerWiseRoPE(
                head_dim=64,
                num_layers=2,
                rotary_pct_per_layer=[0.0, 1.0],
                max_seq_len=128,
            )

    def test_invalid_rotary_pct_too_large(self):
        """Test error when rotary_pct > 1.0"""
        with pytest.raises(ValueError):
            LayerWiseRoPE(
                head_dim=64,
                num_layers=2,
                rotary_pct_per_layer=[0.5, 1.5],
                max_seq_len=128,
            )

    def test_invalid_layer_idx(self):
        """Test error when layer_idx is out of range"""
        rope = LayerWiseRoPE(
            head_dim=64,
            num_layers=4,
            rotary_pct_per_layer=[0.5, 0.5, 1.0, 1.0],
            max_seq_len=128,
        )

        batch, num_heads, seq_len, head_dim = 2, 4, 16, 64
        q = torch.randn(batch, num_heads, seq_len, head_dim)
        k = torch.randn(batch, num_heads, seq_len, head_dim)

        with pytest.raises(ValueError):
            rope.apply_rope_layer(q, k, layer_idx=5)

    def test_sequence_length_exceeds_max(self):
        """Test error when sequence length exceeds max_seq_len"""
        rope = LayerWiseRoPE(
            head_dim=64,
            num_layers=2,
            rotary_pct_per_layer=[0.5, 1.0],
            max_seq_len=128,
        )

        batch, num_heads, seq_len, head_dim = 2, 4, 256, 64  # seq_len > max_seq_len
        q = torch.randn(batch, num_heads, seq_len, head_dim)
        k = torch.randn(batch, num_heads, seq_len, head_dim)

        with pytest.raises(ValueError):
            rope.apply_rope_layer(q, k, layer_idx=0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
