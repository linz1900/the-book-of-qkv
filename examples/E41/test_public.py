"""Public test cases for Multi-Query Attention with RoPE"""

import torch
import pytest
from solution import apply_rope_mqa, MultiQueryAttentionWithRoPE


class TestBasicFunctionality:
    def test_mqa_shapes(self):
        """Test MQA output shapes"""
        batch, num_q_heads, num_kv_heads, seq_len, head_dim = 2, 8, 1, 16, 64
        q = torch.randn(batch, num_q_heads, seq_len, head_dim)
        k = torch.randn(batch, num_kv_heads, seq_len, head_dim)
        v = torch.randn(batch, num_kv_heads, seq_len, head_dim)
        position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch, -1)

        q_rot, k_rot, v_out = apply_rope_mqa(q, k, v, position_ids, head_dim, num_kv_heads)

        assert q_rot.shape == q.shape
        assert k_rot.shape == k.shape
        assert v_out.shape == v.shape

    def test_gqa_shapes(self):
        """Test GQA output shapes"""
        batch, num_q_heads, num_kv_heads, seq_len, head_dim = 2, 8, 2, 16, 64
        q = torch.randn(batch, num_q_heads, seq_len, head_dim)
        k = torch.randn(batch, num_kv_heads, seq_len, head_dim)
        v = torch.randn(batch, num_kv_heads, seq_len, head_dim)
        position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch, -1)

        q_rot, k_rot, v_out = apply_rope_mqa(q, k, v, position_ids, head_dim, num_kv_heads)

        assert q_rot.shape == q.shape
        assert k_rot.shape == k.shape

    def test_norm_preservation(self):
        """RoPE should preserve norms"""
        batch, num_q_heads, num_kv_heads, seq_len, head_dim = 2, 4, 1, 8, 32
        q = torch.randn(batch, num_q_heads, seq_len, head_dim)
        k = torch.randn(batch, num_kv_heads, seq_len, head_dim)
        v = torch.randn(batch, num_kv_heads, seq_len, head_dim)
        position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch, -1)

        q_rot, k_rot, _ = apply_rope_mqa(q, k, v, position_ids, head_dim, num_kv_heads)

        assert torch.allclose(q.norm(), q_rot.norm(), atol=1e-5)
        assert torch.allclose(k.norm(), k_rot.norm(), atol=1e-5)


class TestModule:
    def test_module_initialization(self):
        """Test module initialization"""
        mqa = MultiQueryAttentionWithRoPE(embed_dim=512, num_heads=8, num_kv_heads=1)
        assert mqa.num_heads == 8
        assert mqa.num_kv_heads == 1

    def test_module_forward(self):
        """Test module forward pass"""
        mqa = MultiQueryAttentionWithRoPE(embed_dim=256, num_heads=4, num_kv_heads=1)
        x = torch.randn(2, 16, 256)
        position_ids = torch.arange(16).unsqueeze(0).expand(2, -1)

        output = mqa(x, position_ids)
        assert output.shape == x.shape


class TestErrorHandling:
    def test_invalid_head_division(self):
        """Test error when num_q_heads not divisible by num_kv_heads"""
        batch, num_q_heads, num_kv_heads, seq_len, head_dim = 2, 7, 2, 8, 32
        q = torch.randn(batch, num_q_heads, seq_len, head_dim)
        k = torch.randn(batch, num_kv_heads, seq_len, head_dim)
        v = torch.randn(batch, num_kv_heads, seq_len, head_dim)
        position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch, -1)

        with pytest.raises(ValueError):
            apply_rope_mqa(q, k, v, position_ids, head_dim, num_kv_heads)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
