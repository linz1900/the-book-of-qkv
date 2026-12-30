import pytest
import torch
from solution import StreamingKVCache


def test_frequency_tie_and_changing_tail():
    c = StreamingKVCache(1, 1, 6, "lfu", 1, 2)
    x = torch.arange(8.).view(1, 1, 8, 1)
    c.append(x[:, :, :2], -x[:, :, :2])
    with pytest.raises(RuntimeError):
        c.evict_one_token()
    c.append(x[:, :, 2:6], -x[:, :, 2:6])
    c.mark_access([3, 2, 1])
    assert c.append(x[:, :, 6:], -x[:, :, 6:]) == 2
    ids = [0, 1, 2, 5, 6, 7]
    assert [t.global_position for t in c.token_metadata] == ids
    k, v = c.get_kv()
    assert k.flatten().tolist() == ids and v.equal(-k)


def test_lru_ties_use_insertion_time():
    c = StreamingKVCache(1, 1, 3, "lru")
    x = torch.arange(3.).view(1, 1, 3, 1)
    c.append(x, x)
    for meta in c.token_metadata:
        meta.last_access_time = 2
    c.evict_one_token()
    assert c.get_kv()[0].flatten().tolist() == [1, 2]


def test_first_view_survives_fifo_shift():
    c = StreamingKVCache(1, 1, 4)
    x = torch.arange(1., 5.).reshape(1, 1, 4, 1)
    c.append(x, -x)
    k, v = c.get_kv()
    c.append(k[:, :, :1], v[:, :, :1])
    assert c.get_kv()[0].flatten().tolist() == [2, 3, 4, 1]
    for args in [(0, 1, 4), (1, 1, 4, "fifo", .5, 1)]:
        with pytest.raises(ValueError):
            StreamingKVCache(*args)
