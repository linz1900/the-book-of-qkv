from solution import RoPECacheManager
import pytest

def test_warmup_indices():
    c = RoPECacheManager(head_dim=8,max_seq_len=16)
    c.warm_cache([0,2,15])
    for invalid in ([-1,2],[16],[2.5],[True]):
        with pytest.raises(ValueError):
            c.warm_cache(invalid)
    assert c.get_cache_stats()['total_accesses']==0
