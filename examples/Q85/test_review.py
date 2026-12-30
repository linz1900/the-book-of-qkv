import torch
import pytest
from solution import MultiLayerKVCacheManager


def test_write_flag_precedes_rebalance():
    a=MultiLayerKVCacheManager(2,1,1,64/2**30,'adaptive',torch.float32)
    x=torch.tensor([1.,2.,3.]).view(1,1,3,1)
    a.append(0,x,x)
    a.append(1,x,x)
    for _ in range(97):
        a.get_kv(1)
    assert a.append(0,x[:,:,:1],x[:,:,:1]) is True
    assert a.total_evictions==3 and a.get_layer_quota(0)==1 and a.get_layer_quota(1)==6
    assert a.get_kv(0)[0].flatten().tolist()==[1.]
    assert a.get_available_memory()*2**30 == pytest.approx(32.)


@pytest.mark.parametrize("invalid", [0.5,True])
def test_nonintegral_layer(invalid):
    c=MultiLayerKVCacheManager(2,1,1,64/2**30,"adaptive",torch.float32)
    x=torch.ones((1,1,1,1),dtype=torch.float16)
    with pytest.raises(ValueError):
        c.append(invalid,x,x)
