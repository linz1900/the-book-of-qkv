import pytest
import torch
from solution import QuantizedKVCache


@pytest.mark.parametrize("boolean", [True, False])
def test_masked_cache_attention_forward_and_backward(boolean):
    cache = QuantizedKVCache(1, 1, 2, 2)
    keys = torch.full((1, 1, 2, 2), 300., dtype=torch.float16)
    values = torch.tensor([[[[1., 1.], [7., 7.]]]], dtype=keys.dtype)
    cache.append(0, keys, values)
    query = keys.clone().requires_grad_()
    mask = torch.tensor([[0., -torch.inf], [-torch.inf, -torch.inf]])
    out = cache.compute_attention(0, query, mask.isfinite() if boolean else mask)
    assert out.dtype == query.dtype
    assert out.tolist() == [[[[1., 1.], [0., 0.]]]]
    out.sum().backward()
    torch.testing.assert_close(query.grad, torch.zeros_like(query))


@pytest.mark.parametrize("method", ["int4", "int8"])
def test_finite_half_endpoint_does_not_pollute_visible_value(method):
    cache = QuantizedKVCache(1, 1, 2, 2)
    x = torch.tensor([[[[0., 0.], [65504., -65504.]]]], dtype=torch.float16)
    cache.append(0, x, x, method=method)
    k, v = cache.get_kv(0)
    assert torch.equal(k, x) and torch.equal(v, x)
    out = cache.compute_attention(0, x, torch.tensor([0., -torch.inf]))
    assert torch.equal(out, torch.zeros_like(x))
