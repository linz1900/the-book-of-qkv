import pytest
import torch
from solution import SparseKVCache


@pytest.mark.parametrize("capacity,expected", [(92, 1.), (91, 0.)])
def test_exact_union_and_first_eviction(capacity, expected):
    c = SparseKVCache(1, 1, 64, 10, 50, capacity)
    k = torch.zeros(1, 1, 1000, 1)
    v = k.clone()
    v[:, :, 50] = 92
    c.append(k, v)
    assert c.num_stored_tokens() == capacity
    assert (50 in c.strided_positions) == (capacity == 92)
    assert c.compute_sparse_attention(k[:, :, :1]).item() == pytest.approx(expected)


def test_disabling_only_global_prefix_leaves_stride():
    for stride in (None, 50):
        c = SparseKVCache(1, 1, 64, 0, stride, 65)
        x = torch.arange(65.).reshape(1, 1, 65, 1)
        c.append(x[:, :, :63], x[:, :, :63])
        assert c.num_stored_tokens() == 63
        c.append(x[:, :, 63:], x[:, :, 63:])
        assert c.get_sparse_kv()[0].flatten()[0].item() == (1 if stride is None else 0)
