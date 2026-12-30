import pytest
import torch
from solution import PagedKVCache


def test_reuse_two_pages_without_aliasing():
    cache = PagedKVCache(2, 2, 1, 1, device="cpu")

    def put(sid, *numbers):
        k = torch.tensor(numbers).view(-1, 1, 1)
        cache.append_tokens(sid, k, -k)

    def check(sid, *numbers):
        k, v = cache.gather_kv(sid)
        assert k.flatten().tolist() == list(numbers)
        assert torch.equal(v, -k)

    cache.add_sequence(1)
    put(1, 1, 2, 3)
    assert cache.sequences[1].page_ids == [1, 0]
    cache.remove_sequence(1)
    cache.add_sequence(2)
    cache.add_sequence(3)
    put(2, 7)
    check(2, 7)
    put(3, 8, 9)
    assert [cache.sequences[i].page_ids for i in (2, 3)] == [[0], [1]]
    check(2, 7)
    put(2, 10)
    check(3, 8, 9)
    cache.remove_sequence(3)
    with pytest.raises(ValueError):
        cache.remove_sequence(3)
    assert cache.get_memory_stats()["free_pages"] == 1
    check(2, 7, 10)
