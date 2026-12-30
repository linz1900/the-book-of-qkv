import torch
from solution import apply_rotary_pos_emb, RoPEGradientAnalyzer


def test_quarter_turn_norm_for_nine_positions():
    q=torch.ones(1,1,9,2,requires_grad=True)
    k=(-q.detach()).requires_grad_()
    c,s=torch.zeros_like(q),torch.ones_like(q)
    a,b=apply_rotary_pos_emb(q,k,c,s)
    weight=torch.tensor([3.,4.])
    ((a+b)*weight).sum().backward()
    expected=torch.tensor([4.,-3.]).expand_as(q)
    for t in (q,k):
        torch.testing.assert_close(t.grad,expected)
    analyzer=RoPEGradientAnalyzer(2)
    record=analyzer.analyze_backward(q.grad,k.grad,torch.arange(9)[None])
    assert record["q_grad_norm"]==15 and record["k_grad_rms"]==5
