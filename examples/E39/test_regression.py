import torch
import pytest
from solution import *

@pytest.mark.parametrize("start",[0,2,8])
def test_shape_prefix_and_extend(start):
    m=DynamicRoPE(8,start)
    assert len(m.cos_cached)==start
    q=torch.ones(1,1,2,8)
    initial=m.cos_cached.clone()
    out,_=m(q,q,torch.tensor([[1,13]]))
    assert torch.equal(initial,m.cos_cached[:start])
    assert len(m.cos_cached)==len(m.sin_cached)==m.get_current_max_length()
    torch.testing.assert_close(out[0,0,1,0],torch.tensor(13.).cos()-torch.tensor(13.).sin())
    with pytest.raises(ValueError):m(q,q,torch.tensor([[1,-1]]))
