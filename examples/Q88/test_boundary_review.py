import pytest
import torch
from solution import CompressedKVCache


@pytest.mark.parametrize("boolean", [True, False])
def test_masked_cache_attention_forward_and_backward(boolean):
    cache = CompressedKVCache(1, 2, 2)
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


def test_highest_weight_token_survives_pruning_with_large_half_logits():
    cache = CompressedKVCache(1, 1, 2)
    keys = torch.tensor([[[[300.], [1.]]]], dtype=torch.float16)
    cache.append(keys, -keys, method="prune", queries=keys[:, :, :1],
                 importance_threshold=.5, keep_recent=0)
    assert cache.current_size == 1
    assert cache.get_kv()[1].item() == -300.


def test_infinite_cutoff_does_not_delete_protected_rows():
    from solution import CompressedKVCache
    import torch,pytest
    c=CompressedKVCache(1,1,20)
    t=torch.ones(1,1,20,1)
    with pytest.raises(ValueError):
        c.append(t,t,method='prune',importance_threshold=float('inf'))
    assert c.current_size==0
