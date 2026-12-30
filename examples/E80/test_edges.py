import torch
from solution import MultiLayerKVCacheManager


def test_inactive_and_unallocated_layers_keep_a_slot():
    m = MultiLayerKVCacheManager(4, 1, 1, 96 / 2**30, "adaptive", torch.float32)

    def allocated_bytes():
        return sum(t.untyped_storage().nbytes() for c in m.caches.values()
                   for t in (c.keys, c.values))

    m.allocate_layer(1)
    x = torch.arange(3.).reshape(1, 1, 3, 1)
    m.append(0, x, -x)
    for _ in range(98):
        m.get_kv(0)
    assert list(m.layer_quotas.values()) == [3] * 4
    assert allocated_bytes() == 48
    m.get_kv(0)
    assert list(m.layer_quotas.values()) == [9, 1, 1, 1]
    assert allocated_bytes() == 80 and m.get_memory_usage() * 2**30 == 24
    y = x[:, :, :2] + 20
    assert not m.append(2, y, -y)
    assert [t.item() for t in m.get_kv(2)] == [21, -21]
    m.allocate_layer(3)
    assert allocated_bytes() == 96


def test_reappend_a_view_before_eviction():
    import pytest
    c = MultiLayerKVCacheManager(1, 1, 1, 32 / 2**30, "uniform", torch.float32)
    x = torch.arange(1., 5.).reshape(1, 1, 4, 1)
    c.append(0, x, -x)
    k, v = c.get_kv(0)
    c.append(0, k[:, :, :1], v[:, :, :1])
    with pytest.raises(ValueError):
        c.clear_layer(False)
    k, v = c.get_kv(0)
    assert k.flatten().tolist() == [2, 3, 4, 1]
    assert torch.equal(k, -v)
