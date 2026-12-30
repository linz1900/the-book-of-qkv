from solution import FixedRoPE,BuggyRoPE
import pytest, torch
def test_head_and_index():
    v=torch.tensor([1.,0.]).repeat(1,2,2,1)
    p=torch.tensor([[1,0]])
    old=BuggyRoPE(2)(v,p)
    assert torch.equal(old[:,:,0],v[:,:,0]) and not torch.equal(old[:,:,1],v[:,:,1])
    with pytest.raises(ValueError): FixedRoPE(0)
    x=v.clone().double().requires_grad_()
    y=FixedRoPE(2)(x,torch.tensor([[2**24,2**24+1]]))
    assert not torch.equal(y[:,0],y[:,1])
    g,=torch.autograd.grad(y.square().sum(),x,create_graph=True)
    torch.testing.assert_close(g,2*x)
    h,=torch.autograd.grad(g.sum(),x)
    torch.testing.assert_close(h,2*torch.ones_like(x))
