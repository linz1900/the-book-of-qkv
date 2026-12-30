import torch
import pytest
from solution import *

def manager(n,quota,policy='uniform'):
    return MultiLayerKVCacheManager(n,2,4,n*quota*64/2**30,policy,torch.float32)

def block(*items):
    return torch.tensor(items,dtype=torch.float32).view(1,1,-1,1).expand(1,2,-1,4)

@pytest.mark.parametrize("n",[1,8])
def test_filled_vs_reserved_and_eviction(n):
    m=manager(n,4)
    for i in range(n):
        x=block(1,2,3,4)
        m.append(i,x,-x)
    assert m.get_memory_usage()==n*4*64/2**30
    assert m.get_statistics()["memory_efficiency"]==1.
    y=block(5)
    assert not m.append(0,y,-y)
    assert torch.equal(m.get_kv(0)[0],block(2,3,4,5))
    z=block(6,7,8,9,10,11)
    assert not m.append(0,z,-z)
    assert torch.equal(m.get_kv(0)[1],-block(8,9,10,11))
    assert m.total_evictions==7

def test_adaptive_trigger_and_minimum():
    m=manager(4,10,"adaptive")
    x=block(1)
    for _ in range(99):m.append(0,x,x)
    assert m.rebalance_count==0
    m.get_kv(0)
    assert m.rebalance_count==1 and sum(m.layer_quotas.values())<=40
    assert m.get_layer_quota(1)==1
    y=block(1,2,3)
    m.append(1,y,y)
    assert torch.equal(m.get_kv(1)[0],block(3))

def test_layer_use():
    m=manager(2,10)
    x=block(1,2,3)
    m.append(0,x,x)
    assert m.get_statistics()["layer_stats"][0]["utilization"]==.3
