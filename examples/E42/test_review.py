from concurrent.futures import ThreadPoolExecutor
import pytest
import torch
from solution import RoPECacheManager


def test_concurrent_ordered_reads_then_invalid_lookup():
    c=RoPECacheManager(8,4)
    p=torch.tensor([2,0,2])
    angle=p[:,None]*(10000.**(-torch.arange(0,8,2)/8))
    expected=[fn(angle).repeat(1,2)[None,None] for fn in (torch.cos,torch.sin)]
    with ThreadPoolExecutor(4) as pool:
        for result in pool.map(c.get_cached_rope,[p]*40):
            for actual,ref in zip(result,expected):
                torch.testing.assert_close(actual,ref)
    with pytest.raises(ValueError):
        c.get_cached_rope(torch.tensor([-1,2]))
    assert (c.cache_hits,c.cache_misses)==(40,1)
