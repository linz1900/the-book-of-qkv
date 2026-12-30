"""Public test cases for Bidirectional RoPE"""

import torch
import pytest
from solution import apply_rope_bidirectional


class TestBasicFunctionality:
    def test_output_shapes(self):
        """Test output shapes"""
        batch, num_heads, seq_len, head_dim = 2, 4, 20, 64
        q = torch.randn(batch, num_heads, seq_len, head_dim)
        k = torch.randn(batch, num_heads, seq_len, head_dim)
        position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch, -1)

        q_rot, k_rot = apply_rope_bidirectional(q, k, 10, position_ids, head_dim)

        assert q_rot.shape == q.shape
        assert k_rot.shape == k.shape


class TestCorrectness:
    def test_norm_preservation(self):
        """Test L2 norm preservation"""
        batch, num_heads, seq_len, head_dim = 2, 4, 16, 32
        q = torch.randn(batch, num_heads, seq_len, head_dim)
        k = torch.randn(batch, num_heads, seq_len, head_dim)
        position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch, -1)

        q_rot, k_rot = apply_rope_bidirectional(q, k, 8, position_ids, head_dim)

        assert torch.allclose(q.norm(), q_rot.norm(), atol=1e-5)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
