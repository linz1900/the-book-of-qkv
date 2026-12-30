import pytest
import torch
from solution import NumericallyStableRoPE, stable_apply_rotary_pos_emb


def test_both_interfaces_reject_unintended_broadcasts_and_integer_inputs():
    m = NumericallyStableRoPE(4, 16)
    x = torch.ones(2, 3, 5, 4)
    pos = torch.arange(5)[None]
    for fn in (m, lambda q,k,p: stable_apply_rotary_pos_emb(q,k,p,4,16)):
        for q,k in [(x.int(),x.int()),(x,x[:1]),(x,x[:,:1]),(x,x[:,:,:1]),
                    (x,x.double()),(x,x.to('meta'))]:
            with pytest.raises(ValueError):
                fn(q,k,pos)


def test_extreme_neighbor_pair_has_two_gradient_paths():
    x = torch.randn(1,1,2,8,generator=torch.Generator().manual_seed(198))
    p = torch.tensor([[131071,131072]])
    q,k = x.half().requires_grad_(), (-x).half().requires_grad_()
    a,b = stable_apply_rotary_pos_emb(q,k,p,8,131073)
    angle = p.double()[...,None] * (10000.**(-torch.arange(0,8,2,dtype=torch.double)/8))
    c,s = angle.cos(), angle.sin()
    for ref, out in [(q,a),(k,b)]:
        left,right = ref.double().chunk(2,-1)
        target = torch.cat((c*left-s*right,s*left+c*right), -1).half()
        torch.testing.assert_close(out,target,rtol=0,atol=0)
    (a.float().square().sum()+b.float().square().sum()).backward()
    for tensor in (q,k):
        torch.testing.assert_close(tensor.grad,2*tensor,atol=.001,rtol=0)
