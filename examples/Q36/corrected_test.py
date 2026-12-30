import torch,pytest
from solution import PagedKVCache
@pytest.mark.parametrize('dtype',[torch.float16, torch.float32])
def test_paging_roundtrip(dtype):
    m=PagedKVCache(4,16,8,64,dtype,device="cpu")
    k,v=torch.randn(2,35,8,64)
    for sid in [0,1]:
        m.add_sequence(sid)
        assert m.gather_kv(sid)[0].dtype==dtype
    m.append_tokens(0,k[:10],v[:10])
    m.append_tokens(1,k[:3],v[:3])
    m.append_tokens(0,k[10:],v[10:])
    for sid,n in [(0,35),(1,3)]:
        a,b=m.gather_kv(sid)
        assert torch.equal(a,k[:n].to(dtype)) and torch.equal(b,v[:n].to(dtype))



def _cache():
    # Leave dtype unspecified, as in the original interface.
    cache = PagedKVCache(max_pages=64, page_size=16, num_heads=8, head_dim=64, device="cpu")
    assert cache.key_pages.dtype == cache.value_pages.dtype == torch.float16
    return cache


def _kv(length, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(2, length, 8, 64, generator=g, dtype=torch.float32).unbind(0)


def _check(cache, sid, keys, values, pages):
    seq = cache.sequences[sid]
    assert seq.length == len(keys)
    assert len(seq.page_ids) == pages
    actual_k, actual_v = cache.gather_kv(sid)
    assert actual_k.shape == actual_v.shape == (len(keys), 8, 64)
    for actual, original in ((actual_k, keys), (actual_v, values)):
        # Appending rounds once to the cache dtype. Reading must preserve those bits.
        torch.testing.assert_close(actual, original.half(), rtol=0, atol=0)


def test_append_single_page():
    cache = _cache()
    cache.add_sequence(0)
    kv = _kv(10, 361)
    cache.append_tokens(0, *kv)
    _check(cache, 0, *kv, pages=1)


def test_multi_page_append():
    cache = _cache()
    cache.add_sequence(0)
    kv = _kv(35, 362)
    cache.append_tokens(0, *kv)
    _check(cache, 0, *kv, pages=3)


def test_incremental_append():
    cache = _cache()
    cache.add_sequence(0)
    k1, v1 = _kv(10, 363)
    k2, v2 = _kv(20, 364)
    cache.append_tokens(0, k1, v1)
    _check(cache, 0, k1, v1, pages=1)
    cache.append_tokens(0, k2, v2)
    _check(cache, 0, torch.cat([k1, k2]), torch.cat([v1, v2]), pages=2)


def test_multiple_sequences():
    cache = _cache()
    batches = [_kv(length, 365 + i) for i, length in enumerate((10, 25, 5))]
    for sid in range(3):
        cache.add_sequence(sid)
    for sid, kv in enumerate(batches):
        cache.append_tokens(sid, *kv)
    for sid, pages in enumerate((1, 2, 1)):
        _check(cache, sid, *batches[sid], pages=pages)
    allocated = [p for seq in cache.sequences.values() for p in seq.page_ids]
    assert len(set(allocated)) == 4
