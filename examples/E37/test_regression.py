import torch
import pytest
from solution import *

def test_absolute_offset_and_bounds():
    m=LayerWiseRoPE(8,1,[.5],32)
    q=torch.ones(2,1,2,8)
    ids=torch.tensor([[10,11],[31,2]])
    y,_=m.apply_rope_layer(q,q,0,ids)
    torch.testing.assert_close(y[:,0,:,0],ids.float().cos()-ids.float().sin())
    assert torch.equal(y[...,4:],q[...,4:])
    for bad in (-1,32):
        with pytest.raises(ValueError):
            m.apply_rope_layer(q,q,0,torch.full_like(ids,bad))
