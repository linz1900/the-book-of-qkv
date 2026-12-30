"""Public test cases for RoPE Scaling"""

import torch
import pytest
from solution import apply_rope_with_scaling


class TestScalingMethods:
    def test_linear_scaling(self):
        """Test linear interpolation scaling"""
        batch, num_heads, seq_len, head_dim = 2, 4, 16, 64
        q = torch.randn(batch, num_heads, seq_len, head_dim)
        k = torch.randn(batch, num_heads, seq_len, head_dim)
        position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch, -1)

        q_rot, k_rot = apply_rope_with_scaling(
            q, k, position_ids, "linear", 8192, 2048, head_dim
        )

        assert q_rot.shape == q.shape

    def test_all_methods(self):
        """Test all scaling methods"""
        batch, num_heads, seq_len, head_dim = 2, 4, 16, 64
        q = torch.randn(batch, num_heads, seq_len, head_dim)
        k = torch.randn(batch, num_heads, seq_len, head_dim)
        position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch, -1)

        for method in ["linear", "ntk", "yarn", "dynamic"]:
            q_rot, k_rot = apply_rope_with_scaling(
                q, k, position_ids, method, 8192, 2048, head_dim
            )
            assert not torch.isnan(q_rot).any()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
