import torch
from solution import GuardedSGD

def test_no_path():
    m=torch.nn.Linear(1,1)
    before=m.weight.detach().clone()
    x=torch.ones(1,1)
    log=GuardedSGD(m,.1).step(x,0*x,lambda y,t:t.sum())
    assert not log['updated'] and log['failed']=='unused/weight'
    assert torch.equal(m.weight,before) and m.weight.grad is None
