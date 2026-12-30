import pytest
import torch
from solution import QuantizedKVCache, create_quantized_kv_cache


def test_optional_clipping_changes_the_grid():
    x = torch.full((1, 1, 1, 65), 7.)
    x[..., -1] = -700
    for limit, normal, extreme in [(None, 0, -700), (7., 7, -7)]:
        c = create_quantized_kv_cache(1, 1, 65, 1, clip_abs=limit)
        c.append(0, x, -x, "int4", "per_token")
        k, v = c.get_kv(0)
        assert (k[..., :64] == normal).all() and k[..., -1].item() == extreme
        assert torch.equal(k, -v)
        assert x[..., -1].item() == -700


def test_clipping_validation_and_int8():
    for bad in (0, -1, float("inf"), float("nan"), True):
        with pytest.raises(ValueError):
            QuantizedKVCache(1,1,1,2,clip_abs=bad)
    cache = QuantizedKVCache(1,1,1,2,clip_abs=127.)
    x = torch.tensor([1., 300.]).reshape(1,1,2,1)
    cache.append(0,x,-x,"int8","per_tensor")
    assert cache.get_kv(0)[0].flatten().tolist() == [1.,127.]
