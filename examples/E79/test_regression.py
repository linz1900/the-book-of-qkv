import torch
import pytest
from solution import *

@pytest.mark.parametrize("method",["int8","int4"])
@pytest.mark.parametrize("gran",["per_tensor","per_channel","per_token"])
def test_chunk_scales_zeros_and_odd_width(method,gran):
    c=QuantizedKVCache(1,1,3,8,torch.float32)
    for val,n in [(0.,2),(7.,1),(700.,3)]:
        x=torch.full((1,1,n,3),val)
        c.append(0,x,-x,method,gran)
    k,v=c.get_kv(0)
    torch.testing.assert_close(k[0,0,:,0],torch.tensor([0.,0.,7.,700.,700.,700.]))
    torch.testing.assert_close(v,-k)
    with pytest.raises(ValueError):c.append(0,x,x,method,gran)
    assert c.seq_lengths==[6]

def test_quantization_lattice():
    c=QuantizedKVCache(1,1,8,16,torch.float32)
    x=torch.tensor([0.,7.,-7.,3.5,-3.5,1.4,-1.4,0]).reshape(1,1,1,8)
    c.append(0,x,x,"int4","per_tensor")
    assert torch.equal(c.get_kv(0)[0],x.round())
    assert (x-c.get_kv(0)[0]).abs().max()==.5

def test_memory_includes_scales():
    c=QuantizedKVCache(1,1,8,16,torch.float16)
    x=torch.ones(1,1,1,8)
    c.append(0,x,x)
    assert c.memory_saved_ratio()==1-(8+2)/16

def test_mixed_precision_near_zero():
    c=QuantizedKVCache(1,1,4,16,torch.float16)
    x=torch.tensor([[[[.001,1.,-1.,0.]]]])
    c.append(0,x,x,"int8","per_tensor")
    y=c.get_kv(0)[0]
    assert y.dtype==torch.float16
    assert (y.float()-x).abs().max()<=1/(2*127)+torch.finfo(y.dtype).eps
