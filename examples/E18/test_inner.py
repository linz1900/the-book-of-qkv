import pytest
import torch
from solution import MultiHeadAttention

@pytest.mark.parametrize("bf", [True,False])
def test_independent_width(bf):
    m = MultiHeadAttention(5,2,head_dim=3,kdim=4,vdim=7,batch_first=bf)
    q,k,v = [torch.randn(2,n,d,requires_grad=True) for n,d in [(1,5),(3,4),(3,7)]]
    y,w = m(*[x if bf else x.transpose(0,1) for x in (q,k,v)])
    assert y.shape == ((2,1,5) if bf else (1,2,5))
    assert w.shape == (2,1,3)
    assert m.out_proj.weight.shape == (5,6)
    y.sum().backward()
    assert all(torch.isfinite(x.grad).all() for x in (q,k,v))
    with pytest.raises(ValueError):
        MultiHeadAttention(5,2)
