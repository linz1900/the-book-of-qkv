"""Private evaluation for Sparse KV Cache"""

import pytest
import torch
from solution import SparseKVCache


class TestSparseKVCachePrivate:
    def test_high_compression_long_sequence(self):
        """Test high compression on very long sequences"""
        cache = SparseKVCache(4, 16, local_window=32, num_global_tokens=8, stride=64)
        # Process 1000 tokens
        for _ in range(100):
            keys = torch.randn(1, 4, 10, 16)
            cache.append(keys, keys)
        savings = cache.get_memory_savings()
        assert savings > 0.85  # Should save > 85%

    def test_strided_pattern_correct(self):
        """Test strided tokens are stored correctly"""
        cache = SparseKVCache(2, 4, local_window=5, num_global_tokens=2, stride=5)
        keys = torch.randn(1, 2, 20, 4)
        cache.append(keys, keys)
        # Should have strided tokens at positions 5, 10, 15 (3 tokens)
        assert len(cache.strided_keys) == 3

    def test_attention_mask_shape(self):
        """Test sparse attention mask generation"""
        cache = SparseKVCache(2, 4, local_window=10, num_global_tokens=5, stride=20)
        mask = cache.get_attention_mask(50)
        assert mask.shape == (50, 50)

    def test_empty_cache(self):
        """Test operations on empty cache"""
        cache = SparseKVCache(2, 4, local_window=10, num_global_tokens=0, stride=10)
        k, v = cache.get_sparse_kv()
        assert k.shape[2] == 0

    def test_scalability(self):
        """Test handling very long sequences (32K tokens)"""
        cache = SparseKVCache(8, 32, local_window=64, num_global_tokens=16, stride=128)
        # Stream 32K tokens in chunks
        for _ in range(3200):
            keys = torch.randn(1, 8, 10, 32, dtype=torch.float16)
            cache.append(keys, keys)
        assert cache.total_tokens_seen == 32000
        # Should store far fewer than 32K
        assert cache.num_stored_tokens() < 1000


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
