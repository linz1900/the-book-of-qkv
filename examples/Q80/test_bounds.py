import pytest
import torch
from solution import RoPECacheManager

def test_bounds_and_hit_accounting():
    c = RoPECacheManager(head_dim=4, max_seq_len=4)
    with pytest.raises(ValueError):
        c.get_cached_rope(torch.tensor([[-1, 2]]))
    assert (c.cache_hits, c.cache_misses) == (0, 1)
    cos, sin = c.get_cached_rope(torch.empty(1, 0, dtype=torch.long))
    assert cos.shape == sin.shape == (1, 1, 0, 4)
    assert c.cache_hits == 0
    c.get_cached_rope(torch.tensor([3]))
    assert c.cache_hits == 1
