import pytest
import torch
from solution import StreamingKVCache


@pytest.mark.parametrize("boolean", [True, False])
def test_masked_cache_attention_forward_and_backward(boolean):
    cache = StreamingKVCache(1, 2, 2)
    keys = torch.full((1, 1, 2, 2), 300., dtype=torch.float16)
    values = torch.tensor([[[[1., 1.], [7., 7.]]]], dtype=keys.dtype)
    cache.append(keys, values)
    query = keys.clone().requires_grad_()
    mask = torch.tensor([[0., -torch.inf], [-torch.inf, -torch.inf]])
    out = cache.compute_attention(query, mask.isfinite() if boolean else mask)
    assert out.dtype == query.dtype
    assert out.tolist() == [[[[1., 1.], [0., 0.]]]]
    out.sum().backward()
    torch.testing.assert_close(query.grad, torch.zeros_like(query))


@pytest.mark.parametrize("policy", ["lru", "lfu"])
def test_access_counts_follow_visible_slots_after_eviction(policy):
    cache = StreamingKVCache(1, 1, 3, eviction_policy=policy)
    x = torch.arange(4.).reshape(1, 1, 4, 1)
    cache.append(x, x)  # Current slots represent stream positions 1, 2, 3.
    q = torch.ones(1, 1, 2, 1)
    cache.compute_attention(q, torch.tensor([[True, False, False], [True, False, False]]))
    cache.compute_attention(q, torch.full((2, 3), -torch.inf))
    assert [t.access_count for t in cache.token_metadata] == [2, 1, 1]
    cache.append(x[:, :, :1], x[:, :, :1])
    assert [t.global_position for t in cache.token_metadata] == [1, 3, 4]
