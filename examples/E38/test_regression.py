import torch
import pytest
from solution import *

@pytest.mark.parametrize("p",[0,10000,130003])
def test_same_input_and_two_branch_gradient(p):
    q=torch.tensor([[[[1.,2.,-1.,.5]]]],dtype=torch.float16,requires_grad=True)
    k=(-q.detach()).requires_grad_()
    ids=torch.tensor([[p]])
    a,b=stable_apply_rotary_pos_emb(q,k,ids,4)
    phase=torch.tensor([p,p/100,p,p/100],dtype=torch.float64)
    ref=q.double()*phase.cos()+rotate_half(q.double())*phase.sin()
    torch.testing.assert_close(a,ref.half(),rtol=0,atol=0)
    assert torch.autograd.grad(a.sum(),k,allow_unused=True,retain_graph=True)[0] is None
    loss=a.float().square().sum()+b.float().square().sum()
    loss.backward()
    for z in (q,k):
        assert torch.isfinite(z.grad).all()
        torch.testing.assert_close(z.grad,2*z,rtol=.001,atol=.001)

def test_half_precision_loses_information_before_rotation():
    x=torch.tensor([[[[4.0018,0.]]]])
    out,_=stable_apply_rotary_pos_emb(x.half(),x.half(),torch.tensor([[0]]),2)
    assert (out.float()-x).abs().max()>1e-3
    assert torch.equal(out,x.half())

def test_module_matches_function():
    x=torch.arange(8,dtype=torch.float16).reshape(1,1,2,4)
    ids=torch.tensor([[7,31]])
    assert torch.equal(NumericallyStableRoPE(4,32)(x,x,ids)[0],stable_apply_rotary_pos_emb(x,x,ids,4)[0])
