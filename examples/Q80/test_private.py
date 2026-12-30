"""Private evaluation for RoPE Cache Manager"""

import torch
import pytest
import threading
from solution import RoPECacheManager, compare_tables


class TestThreadSafety:
    def test_concurrent_access(self):
        """Test thread-safe cache access"""
        cache_mgr = RoPECacheManager(head_dim=64, max_seq_len=2048)

        results = []

        def access_cache():
            position_ids = torch.randint(0, 1000, (2, 32))
            cos, sin = cache_mgr.get_cached_rope(position_ids)
            results.append(cos is not None)

        threads = [threading.Thread(target=access_cache) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(results) == 10 and all(results)


class TestPerformance:
    def test_both_timing_paths(self):
        stats = compare_tables(repeats=2, loops=2, warmup=1)
        assert set(stats) == {"lookup", "recompute"}
        assert min(stats.values()) > 0

    def test_fifty_random_rotations(self):
        # Check both outputs, independently of wall-clock speed on this machine.
        cache = RoPECacheManager(128, 4096)
        position_ids = torch.arange(128)[None].expand(4, -1)
        generator = torch.Generator().manual_seed(17)
        for _ in range(50):
            q, k = torch.randn(2, 4, 8, 128, 128, generator=generator)
            qr, kr = cache.apply_cached_rope(q, k, position_ids)
            torch.testing.assert_close(qr[:, :, 0], q[:, :, 0])
            torch.testing.assert_close(kr[:, :, 0], k[:, :, 0])
        assert cache.get_cache_stats()["cache_hits"] == 50

    def test_bad_layout_does_not_count_as_a_hit(self):
        with pytest.raises(ValueError):
            RoPECacheManager(4,8,dtype=torch.int32)
        c = RoPECacheManager(4, 8)
        x = torch.zeros(1, 2, 3, 4)
        with pytest.raises(ValueError):
            c.apply_cached_rope(x, x, torch.tensor([[1,2,3],[4,5,6]]))
        assert c.get_cache_stats()["total_accesses"] == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
