"""Public test cases for RoPE Cache Manager"""

import torch
import pytest
from solution import RoPECacheManager


class TestBasicFunctionality:
    def test_initialization(self):
        """Test cache initialization"""
        cache_mgr = RoPECacheManager(head_dim=64, max_seq_len=1024)
        assert cache_mgr.head_dim == 64
        assert cache_mgr.max_seq_len == 1024

    def test_cache_retrieval(self):
        """Test retrieving cached values"""
        cache_mgr = RoPECacheManager(head_dim=64, max_seq_len=1024)
        position_ids = torch.arange(16).unsqueeze(0).expand(2, -1)

        cos, sin = cache_mgr.get_cached_rope(position_ids)

        assert cos is not None
        assert sin is not None

    def test_apply_cached_rope(self):
        """Test applying RoPE with cache"""
        cache_mgr = RoPECacheManager(head_dim=64, max_seq_len=1024)

        batch, num_heads, seq_len, head_dim = 2, 4, 16, 64
        q = torch.randn(batch, num_heads, seq_len, head_dim)
        k = torch.randn(batch, num_heads, seq_len, head_dim)
        position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch, -1)

        q_rot, k_rot = cache_mgr.apply_cached_rope(q, k, position_ids)

        assert q_rot.shape == q.shape
        assert k_rot.shape == k.shape


class TestCacheStatistics:
    def test_cache_hits(self):
        """Test cache hit tracking"""
        cache_mgr = RoPECacheManager(head_dim=32, max_seq_len=512)

        position_ids = torch.arange(10).unsqueeze(0)
        cache_mgr.get_cached_rope(position_ids)

        stats = cache_mgr.get_cache_stats()
        assert stats["cache_hits"] > 0

    def test_reset_stats(self):
        """Test statistics reset"""
        cache_mgr = RoPECacheManager(head_dim=32, max_seq_len=512)

        position_ids = torch.arange(10).unsqueeze(0)
        cache_mgr.get_cached_rope(position_ids)

        cache_mgr.reset_stats()
        stats = cache_mgr.get_cache_stats()
        assert stats["cache_hits"] == 0


class TestErrorHandling:
    def test_position_out_of_range(self):
        """Test error when position exceeds max_seq_len"""
        cache_mgr = RoPECacheManager(head_dim=64, max_seq_len=100)

        position_ids = torch.tensor([[0, 50, 150]])  # 150 > 100

        with pytest.raises(ValueError):
            cache_mgr.get_cached_rope(position_ids)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
