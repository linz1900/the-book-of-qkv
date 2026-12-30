"""Public tests for Sparse KV Cache"""

import pytest
import torch
from solution import SparseKVCache


class TestSparseKVCache:
    def test_local_window_storage(self):
        cache = SparseKVCache(2, 4, local_window=10, num_global_tokens=0, stride=1000)
        keys = torch.randn(1, 2, 20, 4)
        cache.append(keys, keys)
        # Should only keep last 10 in local window
        assert cache.local_keys.shape[2] == 10

    def test_global_tokens(self):
        cache = SparseKVCache(2, 4, local_window=5, num_global_tokens=3, stride=1000)
        keys = torch.randn(1, 2, 10, 4)
        cache.append(keys, keys)
        # First 3 should be in global
        assert cache.global_keys.shape[2] == 3

    def test_memory_savings(self):
        cache = SparseKVCache(2, 4, local_window=20, num_global_tokens=5, stride=10)
        keys = torch.randn(1, 2, 100, 4)
        cache.append(keys, keys)
        savings = cache.get_memory_savings()
        assert savings > 0.5

    def test_sparse_attention(self):
        cache = SparseKVCache(2, 4, local_window=10, num_global_tokens=2, stride=20)
        keys = torch.randn(1, 2, 30, 4)
        cache.append(keys, keys)
        query = torch.randn(1, 2, 1, 4)
        output = cache.compute_sparse_attention(query)
        assert output.shape == (1, 2, 1, 4)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
