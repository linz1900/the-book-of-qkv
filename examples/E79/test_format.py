import torch
import pytest
from solution import QuantizedKVCache


def test_wire_format_and_wrong_offset():
    cache = QuantizedKVCache(1, 1, 3, 2)
    x = torch.tensor([[[[-7., 2., 4.2]]]])
    data, scale = cache.quantize_int4(x, 'per_token')
    assert data.flatten().tolist() == [161, 140]
    assert cache.dequantize_int4(data, scale, 3).flatten().tolist() == [-7., 2., 4.]
    legacy = torch.tensor([[[[144,11]]]], dtype=torch.uint8)
    assert cache.dequantize_int4(legacy, scale, 3).flatten().tolist() == [-8., 1., 3.]
    cache.append(0, x, x, 'int4')
    assert cache.memory_saved_ratio() == pytest.approx(1 - (2+2)/6)


@pytest.mark.parametrize("method", ["int4","int8"])
def test_decode_and_attention_against_dense(method):
    c = QuantizedKVCache(1, 1, 3, 2, torch.float32)
    k = torch.tensor([[[[1.,0.,0.], [0.,1.,0.]]]])
    v = torch.tensor([[[[2.,2.,2.], [6.,6.,6.]]]])
    q = torch.ones(1,1,1,3)
    for n in range(2):
        c.append(0, k[:,:,n:n+1], v[:,:,n:n+1], method)
    dense = torch.nn.functional.scaled_dot_product_attention(q,k,v)
    torch.testing.assert_close(c.compute_attention(0,q), dense)
