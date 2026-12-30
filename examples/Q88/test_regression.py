import torch
import pytest
from solution import *

import torch,pytest
from solution import CompressedKVCache
def make(h=2,d=4):return CompressedKVCache(h,d,128,torch.double)

@pytest.mark.parametrize("b,h,s,d",[(1,2,50,32),(2,3,4,8),(1,2,8,4)])
def test_shape_and_rank_one(b,h,s,d):
    left=torch.arange(1,b*h*s+1,dtype=torch.double).reshape(b,h,s,1)
    x=left*torch.arange(1,d+1,dtype=torch.double)
    c=make(h,d);c.append(x,-2*x,"low_rank",rank=1)
    k,v=c.get_kv()
    torch.testing.assert_close(k,x)
    torch.testing.assert_close(v,-2*x)
    c.append(x,x)
    assert c.get_kv()[0].shape==(b,h,2*s,d)

def test_fp16():
    x=torch.ones(1,2,7,4,dtype=torch.float16)
    c=make();c.append(x,x,"low_rank",rank=1)
    torch.testing.assert_close(c.get_kv()[0],x)

def test_invalid_before_append():
    x=torch.ones(1,2,7,4)
    c=make()
    with pytest.raises(ValueError): c.append(x,x,"low_rank",rank=0)
    assert c.current_size==0

def test_prune_all():
    x=torch.zeros(1,2,7,4); c=make()
    c.append(x,x,'prune',keep_recent=0,importance_threshold=1.)
    assert c.get_kv()[0].size(2)==0

def test_all_blocked():
    x=torch.ones(1,2,7,4);c=make();c.append(x,x)
    assert c.compute_attention(x,torch.full((7,7),-torch.inf)).abs().max()==0

def test_reject_and_accept():
    x=torch.zeros(1,2,20,4)
    v=x.clone();v[:,:,:10]=2
    c=make();c.append(x,v)
    assert c.auto_compress(2,0)['params'] is None
    assert c.auto_compress(2,0,x)['params'] is None
    assert c.current_size==20 and c.keys.shape[2]==20
    assert c.auto_compress(2,1.01,x)['best_ratio']==2
    assert c.current_size==10


def test_real_attention_can_disagree_with_key_norm():
    x=torch.tensor([[[[-100.],[1.],[2.]]]])
    q=torch.ones(1,1,1,1)
    c=CompressedKVCache(1,1,3)
    c.append(x,x,"prune",importance_threshold=.05,keep_recent=1,queries=q)
    assert torch.equal(c.get_kv()[0],x[:,:,1:])
    with pytest.raises(ValueError):c.append(x,x)
    assert c.current_size==2

def test_predictable_pruning_and_quality():
    x=torch.zeros(1,2,100,4)
    x[:,:,:20]=1
    c=make()
    c.append(x,x,"prune",importance_threshold=.2,keep_recent=10)
    assert c.get_compression_stats()['compression_ratio']==pytest.approx(100/30)
    assert c.measure_quality(c.compute_attention(x),x)==0
    y=torch.ones_like(x)
    d=make()
    d.append(y,y,"prune",importance_threshold=.2,keep_recent=10)
    assert d.current_size==100
