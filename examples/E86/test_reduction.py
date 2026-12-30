import torch
from solution import pair_loss


def test_avoid_half_reduction_overflow():
    s = torch.full((100,1),-1000.,dtype=torch.float16,requires_grad=True)
    loss = pair_loss(s, torch.ones_like(s,dtype=torch.bool))
    assert loss.dtype == torch.float32 and loss.item() == 1000
    loss.backward()
    torch.testing.assert_close(s.grad,torch.full_like(s,-.01))


def test_multiple_positives_and_alternative_objectives():
    z = torch.zeros(1,3,requires_grad=True)
    mask = torch.tensor([[True,True,False]])
    lp = z.log_softmax(-1)[0]
    losses = (pair_loss(z,mask),-lp[0],-lp[:2].logsumexp(0),-lp[:2].mean())
    expected = ([-.5,-.5,.5],[-2/3,1/3,1/3],[-1/6,-1/6,1/3],[-1/6,-1/6,1/3])
    for loss,values in zip(losses,expected):
        grad, = torch.autograd.grad(loss,z,retain_graph=True)
        torch.testing.assert_close(grad,torch.tensor([values]))
    z = torch.tensor([[3.,1.,1.]]).log().requires_grad_()
    lp = z.log_softmax(-1)[0]
    grad, = torch.autograd.grad(-lp[:2].logsumexp(0),z,retain_graph=True)
    torch.testing.assert_close(grad,torch.tensor([[-.15,-.05,.2]]))
    grad, = torch.autograd.grad(-lp[:2].mean(),z)
    torch.testing.assert_close(grad,torch.tensor([[.1,-.3,.2]]))

def test_finite_mean_despite_large_sum():
    import pytest
    from solution import siglip
    s=torch.full((4,1),-1.e38,requires_grad=True)
    loss=pair_loss(s,torch.ones_like(s,dtype=torch.bool))
    torch.testing.assert_close(loss,torch.tensor(1.e38))
    loss.backward()
    torch.testing.assert_close(s.grad,torch.full_like(s,-.25))
    with pytest.raises(ValueError):
        siglip(torch.eye(1),torch.eye(1),1.e40,-1.e40)
