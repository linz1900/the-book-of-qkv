"""Private evaluation for Multi-Query Attention with RoPE"""

import torch
import pytest
from solution import apply_rope_mqa, MultiQueryAttentionWithRoPE


class TestAdvancedShapes:
    def test_various_kv_head_counts(self):
        """Test various KV head configurations"""
        batch, num_q_heads, seq_len, head_dim = 2, 16, 32, 64

        for num_kv_heads in [1, 2, 4, 8, 16]:
            q = torch.randn(batch, num_q_heads, seq_len, head_dim)
            k = torch.randn(batch, num_kv_heads, seq_len, head_dim)
            v = torch.randn(batch, num_kv_heads, seq_len, head_dim)
            position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch, -1)

            q_rot, k_rot, v_out = apply_rope_mqa(q, k, v, position_ids, head_dim, num_kv_heads)

            assert q_rot.shape[1] == num_q_heads
            assert k_rot.shape[1] == num_kv_heads


class TestGradientFlow:
    def test_backward_pass(self):
        """Test gradient flow through MQA RoPE"""
        batch, num_q_heads, num_kv_heads, seq_len, head_dim = 2, 8, 1, 16, 64
        q = torch.randn(batch, num_q_heads, seq_len, head_dim, requires_grad=True)
        k = torch.randn(batch, num_kv_heads, seq_len, head_dim, requires_grad=True)
        v = torch.randn(batch, num_kv_heads, seq_len, head_dim)
        position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch, -1)

        q_rot, k_rot, _ = apply_rope_mqa(q, k, v, position_ids, head_dim, num_kv_heads)
        loss = (q_rot ** 2).sum() + (k_rot ** 2).sum()
        loss.backward()

        assert q.grad is not None
        assert k.grad is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
