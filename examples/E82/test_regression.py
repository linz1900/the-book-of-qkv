import torch
import pytest
from solution import *

def test_live_parent_and_cleanup():
    c=PrefixCachingManager(1,2,160)
    x=torch.ones(1,1,100,2)
    c.append("base",x,x)
    for i in range(3):
        c.fork_sequence("base",i)
        c.append(i,x[:,:,:20],-x[:,:,:20])
    assert c.compute_memory_savings()==pytest.approx(1-160/460)
    with pytest.raises(ValueError):c.append(0,x,x)
    assert c.total_tokens_stored==160
    c.delete_sequence("base")
    assert c.compute_memory_savings()==pytest.approx(1-160/360)
    for i in range(3):c.delete_sequence(i)
    assert c.total_tokens_stored==0 and not c.roots

def test_delete_parent_and_reuse_identifier():
    c=PrefixCachingManager(1,2,10)
    x=torch.ones(1,1,1,2)
    c.append(0,x,x)
    c.fork_sequence(0,1)
    c.append(1,x,x)
    c.fork_sequence(1,2)
    c.delete_sequence(1)
    c.fork_sequence(0,1)
    c.append(1,x,-x)
    assert c.find_common_prefix([1,2])==1
    for i in range(3): c.delete_sequence(i)
    assert c.total_tokens_stored==0
