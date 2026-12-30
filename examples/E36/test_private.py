"""Private evaluation for Bidirectional RoPE"""

import torch
import pytest
from solution import apply_rope_bidirectional


class TestBoundaryHandling:
    def test_prefix_generation_boundary(self):
        """Test smooth transition at prefix-generation boundary"""
        batch, num_heads, seq_len, head_dim = 2, 4, 20, 64
        prefix_length = 10

        q = torch.randn(batch, num_heads, seq_len, head_dim)
        k = torch.randn(batch, num_heads, seq_len, head_dim)
        position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch, -1)

        q_rot, k_rot = apply_rope_bidirectional(q, k, prefix_length, position_ids, head_dim)

        assert not torch.isnan(q_rot).any()
        assert not torch.isnan(k_rot).any()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
