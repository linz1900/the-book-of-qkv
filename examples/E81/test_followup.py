import pytest
import torch
from solution import StreamingKVCache


def test_global_id_after_fifo_shift():
    c = StreamingKVCache(1,1,3)
    x = torch.arange(4.).reshape(1,1,4,1)
    c.append(x,-x)
    assert c.get_statistics()["hit_rate"] is None
    assert c.lookup_global(0) is None
    snapshot = c.lookup_global(1)
    assert [t.item() for t in snapshot] == [1.,-1.]
    c.get_kv()
    c.mark_access([0])
    for bad in (-1, 4, True):
        with pytest.raises(ValueError):
            c.lookup_global(bad)
    assert c.get_statistics()["hit_rate"] == .5
    c.reset()
    assert c.get_statistics()["hit_rate"] is None
    assert snapshot[0].item() == 1.


def test_hit_changes_lru_order():
    c = StreamingKVCache(1,1,3,"lru")
    x = torch.arange(4.).reshape(1,1,4,1)
    c.append(x[:,:,:3], x[:,:,:3])
    c.lookup_global(0)
    c.append(x[:,:,3:],x[:,:,3:])
    assert c.get_kv()[0].flatten().tolist() == [0,2,3]
    assert c.lookup_global(1) is None
