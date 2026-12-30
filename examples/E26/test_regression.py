import torch
from solution import DecoderBlock

def test_no_visible_keys():
    m=DecoderBlock(16,2,d_ff=32,dropout=0.)
    x=torch.randn(2,3,16,requires_grad=True)
    out=m(x,torch.zeros(3,3))
    out.sum().backward()
    assert torch.isfinite(out).all() and torch.isfinite(x.grad).all()
