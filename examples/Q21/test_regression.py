import torch
from solution import AttentionWithDropout

def test_integer_mask_backward():
    m=AttentionWithDropout(16,2).eval()
    x=torch.randn(2,4,16,requires_grad=True)
    blocked=torch.ones(2,4,4,dtype=torch.long)
    assert not m.get_attention_weights(x,blocked).any()
    m(x,blocked).sum().backward()
    assert torch.isfinite(x.grad).all()
