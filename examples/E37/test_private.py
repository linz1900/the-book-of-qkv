"""Private evaluation for Layer-Wise RoPE - comprehensive testing"""

import torch
import pytest
from solution import LayerWiseRoPE


class TestAdvancedCorrectness:
    def test_progressive_rotary_dimensions(self):
        """Test that different layers truly use different rotary dimensions"""
        rope = LayerWiseRoPE(
            head_dim=128,
            num_layers=4,
            rotary_pct_per_layer=[0.25, 0.5, 0.75, 1.0],
            max_seq_len=256,
        )

        batch, num_heads, seq_len, head_dim = 2, 8, 32, 128
        q = torch.randn(batch, num_heads, seq_len, head_dim)
        k = torch.randn(batch, num_heads, seq_len, head_dim)

        outputs = []
        for layer_idx in range(4):
            q_rot, k_rot = rope.apply_rope_layer(q, k, layer_idx)
            outputs.append((q_rot, k_rot))

        # Different layers should produce different outputs
        for i in range(3):
            assert not torch.allclose(outputs[i][0], outputs[i + 1][0])

    def test_rotary_dim_calculation_edge_cases(self):
        """Test rotary dimension calculation handles odd results correctly"""
        # 0.33 * 64 = 21.12 -> should round to 22 (even)
        rope = LayerWiseRoPE(
            head_dim=64,
            num_layers=3,
            rotary_pct_per_layer=[0.33, 0.66, 1.0],
            max_seq_len=128,
        )

        for layer_idx in range(3):
            rotary_dim = rope.get_rotary_dim(layer_idx)
            assert rotary_dim % 2 == 0, f"rotary_dim must be even, got {rotary_dim}"
            assert rotary_dim <= 64


class TestMemoryOptimization:
    def test_cache_size_efficiency(self):
        """Test that cache only stores maximum needed dimension"""
        rope = LayerWiseRoPE(
            head_dim=128,
            num_layers=8,
            rotary_pct_per_layer=[0.25] * 6 + [0.5] * 2,  # Max is 0.5
            max_seq_len=512,
        )

        max_rotary_dim = 64  # 0.5 * 128
        expected_cache_dim = max_rotary_dim // 2

        assert rope.cos_cached.shape[1] == expected_cache_dim
        assert rope.sin_cached.shape[1] == expected_cache_dim

    def test_multiple_identical_percentages(self):
        """Test efficiency when many layers share same rotary percentage"""
        # All layers use same percentage - should be very memory efficient
        rope = LayerWiseRoPE(
            head_dim=64,
            num_layers=24,
            rotary_pct_per_layer=[0.5] * 24,
            max_seq_len=1024,
        )

        # Only one unique rotary dim
        assert len(set(rope.rotary_dims)) == 1
        assert all(dim == 32 for dim in rope.rotary_dims)


class TestGradientFlow:
    def test_gradient_flow_all_layers(self):
        """Test gradient flows correctly through all layers"""
        rope = LayerWiseRoPE(
            head_dim=64,
            num_layers=4,
            rotary_pct_per_layer=[0.25, 0.5, 0.75, 1.0],
            max_seq_len=128,
        )

        batch, num_heads, seq_len, head_dim = 2, 4, 16, 64

        for layer_idx in range(4):
            q = torch.randn(batch, num_heads, seq_len, head_dim, requires_grad=True)
            k = torch.randn(batch, num_heads, seq_len, head_dim, requires_grad=True)

            q_rot, k_rot = rope.apply_rope_layer(q, k, layer_idx)
            loss = (q_rot ** 2).sum() + (k_rot ** 2).sum()
            loss.backward()

            assert q.grad is not None
            assert k.grad is not None
            assert not torch.isnan(q.grad).any()
            assert not torch.isnan(k.grad).any()

    def test_gradient_magnitude_consistency(self):
        """Test that gradients have reasonable magnitude across layers"""
        rope = LayerWiseRoPE(
            head_dim=64,
            num_layers=3,
            rotary_pct_per_layer=[0.25, 0.5, 1.0],
            max_seq_len=128,
        )

        batch, num_heads, seq_len, head_dim = 2, 4, 16, 64
        q = torch.randn(batch, num_heads, seq_len, head_dim, requires_grad=True)
        k = torch.randn(batch, num_heads, seq_len, head_dim, requires_grad=True)

        q_rot, k_rot = rope.apply_rope_layer(q, k, layer_idx=1)
        loss = q_rot.sum()
        loss.backward()

        # Gradient should have reasonable magnitude
        assert q.grad.abs().max() < 1000
        assert q.grad.abs().min() < 10


class TestDifferentDtypes:
    def test_fp16_support(self):
        """Test with fp16 dtype"""
        rope = LayerWiseRoPE(
            head_dim=64,
            num_layers=2,
            rotary_pct_per_layer=[0.5, 1.0],
            max_seq_len=128,
        )

        batch, num_heads, seq_len, head_dim = 2, 4, 16, 64
        q = torch.randn(batch, num_heads, seq_len, head_dim, dtype=torch.float16)
        k = torch.randn(batch, num_heads, seq_len, head_dim, dtype=torch.float16)

        q_rot, k_rot = rope.apply_rope_layer(q, k, layer_idx=0)

        assert q_rot.dtype == torch.float16
        assert k_rot.dtype == torch.float16
        assert not torch.isnan(q_rot).any()

    def test_bfloat16_support(self):
        """Test with bfloat16 dtype"""
        rope = LayerWiseRoPE(
            head_dim=64,
            num_layers=2,
            rotary_pct_per_layer=[0.5, 1.0],
            max_seq_len=128,
        )

        batch, num_heads, seq_len, head_dim = 2, 4, 16, 64
        q = torch.randn(batch, num_heads, seq_len, head_dim, dtype=torch.bfloat16)
        k = torch.randn(batch, num_heads, seq_len, head_dim, dtype=torch.bfloat16)

        q_rot, k_rot = rope.apply_rope_layer(q, k, layer_idx=1)

        assert q_rot.dtype == torch.bfloat16
        assert not torch.isnan(q_rot).any()


class TestLargeScale:
    def test_many_layers(self):
        """Test with large number of layers (typical for LLMs)"""
        # Simulate 32-layer model with varying rotary percentages
        rotary_pct_per_layer = [0.5 + 0.5 * (i / 31) for i in range(32)]

        rope = LayerWiseRoPE(
            head_dim=128,
            num_layers=32,
            rotary_pct_per_layer=rotary_pct_per_layer,
            max_seq_len=2048,
        )

        batch, num_heads, seq_len, head_dim = 2, 16, 64, 128
        q = torch.randn(batch, num_heads, seq_len, head_dim)
        k = torch.randn(batch, num_heads, seq_len, head_dim)

        # Test middle layer
        q_rot, k_rot = rope.apply_rope_layer(q, k, layer_idx=16)

        assert q_rot.shape == q.shape
        assert not torch.isnan(q_rot).any()

    def test_long_sequences(self):
        """Test with long sequence lengths"""
        rope = LayerWiseRoPE(
            head_dim=64,
            num_layers=4,
            rotary_pct_per_layer=[0.5, 0.5, 1.0, 1.0],
            max_seq_len=4096,
        )

        batch, num_heads, seq_len, head_dim = 1, 8, 2048, 64
        q = torch.randn(batch, num_heads, seq_len, head_dim)
        k = torch.randn(batch, num_heads, seq_len, head_dim)

        q_rot, k_rot = rope.apply_rope_layer(q, k, layer_idx=2)

        assert q_rot.shape == q.shape
        assert not torch.isnan(q_rot).any()


class TestEdgeCases:
    def test_minimal_rotary_percentage(self):
        """Test with very small rotary percentage"""
        rope = LayerWiseRoPE(
            head_dim=128,
            num_layers=2,
            rotary_pct_per_layer=[0.01, 1.0],  # 1% rotary
            max_seq_len=128,
        )

        batch, num_heads, seq_len, head_dim = 2, 4, 16, 128
        q = torch.randn(batch, num_heads, seq_len, head_dim)
        k = torch.randn(batch, num_heads, seq_len, head_dim)

        q_rot, k_rot = rope.apply_rope_layer(q, k, layer_idx=0)

        rotary_dim = rope.get_rotary_dim(0)
        assert rotary_dim >= 2  # Minimum even dimension
        assert rotary_dim <= 128

        # Most dimensions should be unchanged
        assert torch.allclose(q[..., rotary_dim:], q_rot[..., rotary_dim:])

    def test_uniform_rotary_across_layers(self):
        """Test when all layers have same rotary percentage"""
        rope = LayerWiseRoPE(
            head_dim=64,
            num_layers=8,
            rotary_pct_per_layer=[0.75] * 8,
            max_seq_len=256,
        )

        batch, num_heads, seq_len, head_dim = 2, 4, 16, 64
        q = torch.randn(batch, num_heads, seq_len, head_dim)
        k = torch.randn(batch, num_heads, seq_len, head_dim)

        # All layers should produce same output for same input
        outputs = []
        for layer_idx in range(8):
            q_rot, k_rot = rope.apply_rope_layer(q, k, layer_idx)
            outputs.append(q_rot)

        # All outputs should be identical since rotary_dim is same
        for i in range(7):
            assert torch.allclose(outputs[i], outputs[i + 1])


class TestDeviceHandling:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_device(self):
        """Test with CUDA device"""
        device = torch.device("cuda")
        rope = LayerWiseRoPE(
            head_dim=64,
            num_layers=2,
            rotary_pct_per_layer=[0.5, 1.0],
            max_seq_len=128,
            device=device,
        )

        batch, num_heads, seq_len, head_dim = 2, 4, 16, 64
        q = torch.randn(batch, num_heads, seq_len, head_dim, device=device)
        k = torch.randn(batch, num_heads, seq_len, head_dim, device=device)

        q_rot, k_rot = rope.apply_rope_layer(q, k, layer_idx=0)

        assert q_rot.device == device
        assert k_rot.device == device


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
