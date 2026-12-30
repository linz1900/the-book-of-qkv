import torch
import pytest
from solution import QuantizedKVCache


def test_halfway_rounding_exceeds_two_proposed_relative_bounds():
    c = QuantizedKVCache(1,1,1,2,torch.float16)
    v = torch.tensor([7., .5],dtype=torch.float16).view(1,1,2,1)
    c.append(0,v,v,'int4','per_channel')
    for restored in c.get_kv(0):
        assert restored.flatten().tolist()==[7.,0.]
        assert (restored-v).abs().max().item()/v.abs().max().item()==pytest.approx(1/14)
    q=torch.zeros_like(v[:,:,:1])
    reference=torch.nn.functional.scaled_dot_product_attention(q,v,v).item()
    actual=c.compute_attention(0,q).item()
    assert reference==3.75 and actual==3.5
    assert abs(actual-reference)/reference==pytest.approx(1/15)


@pytest.mark.parametrize("invalid", [0.5,True])
def test_nonintegral_layer(invalid):
    c=QuantizedKVCache(1,1,1,2,torch.float16)
    x=torch.ones((1,1,1,1),dtype=torch.float16)
    with pytest.raises(ValueError):
        c.append(invalid,x,x)
