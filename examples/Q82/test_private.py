"""Private evaluation for RoPE Scaling"""

import torch
import pytest
from solution import apply_rope_with_scaling


class TestScalingAccuracy:
    def test_method_differences(self):
        """Test that different methods produce different results"""
        batch, num_heads, seq_len, head_dim = 2, 4, 16, 64
        q = torch.randn(batch, num_heads, seq_len, head_dim)
        k = torch.randn(batch, num_heads, seq_len, head_dim)
        position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch, -1)

        results = []
        for method in ["linear", "ntk", "yarn"]:
            q_rot, _ = apply_rope_with_scaling(
                q, k, position_ids, method, 8192, 2048, head_dim
            )
            results.append(q_rot)

        # Different methods should produce different results
        assert not torch.allclose(results[0], results[1])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
