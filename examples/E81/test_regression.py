import torch
import pytest
from solution import *

def test_fifo_match_configuration_and_metadata():
    m=StreamingKVCache(2,4,5,dtype=torch.float32)
    with pytest.raises(ValueError):m.append(*(torch.ones(1,2,5,2),)*2)
    assert m.current_size==0
    x=torch.arange(56.).reshape(1,2,7,4)
    assert m.append(x,-x)==2
    k,v=m.get_kv()
    assert torch.equal(k,x[:,:,2:]) and torch.equal(v,-k)
    assert [t.global_position for t in m.token_metadata]==list(range(2,7))
