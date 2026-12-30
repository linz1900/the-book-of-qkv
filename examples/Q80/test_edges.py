import pytest
import torch
from solution import RoPECacheManager


def test_strict_hit_target_and_result_storage():
    cache = RoPECacheManager(8, 100000)
    for _ in range(19):
        cache.get_cached_rope(torch.tensor([99999, 0, 99999]))
    with pytest.raises(ValueError):
        cache.get_cached_rope(torch.tensor([99999, 0, 100000]))
    cache.warm_cache([99999])
    assert cache.get_cache_stats()["hit_rate"] == .95
    result = cache.get_cached_rope(torch.arange(100000))
    assert cache.get_cache_stats()["hit_rate"] == 20 / 21
    assert cache.get_memory_usage() == 3200000
    assert sum(t.numel() * t.element_size() for t in result) == 6400000


def test_invalid_rows_cannot_be_published_as_hits():
    with pytest.raises(ValueError, match="phase"):
        RoPECacheManager(32, 100000, theta=torch.finfo(torch.float32).tiny)


def test_third_positional_argument_selects_device():
    mgr = RoPECacheManager(8, 4, torch.device("cpu"))
    cos, sin = mgr.get_cached_rope(torch.tensor([0]))
    assert torch.equal(cos, torch.ones_like(cos))
    assert torch.equal(sin, torch.zeros_like(sin))
