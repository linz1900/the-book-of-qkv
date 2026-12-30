import pytest
import torch
from torch.nn.functional import normalize
from solution import clip_loss,symmetric_ce


def test_uneven_shards_values_and_gradients():
    gen = torch.Generator().manual_seed(829)
    a,b = [torch.randn(6,5,requires_grad=True,generator=gen) for _ in range(2)]
    parts = list(zip(a.split([2,1,3]),b.split([2,1,3])))
    result = clip_loss(parts,.5,4)
    ref = symmetric_ce(normalize(a)@normalize(b).T/.5)
    torch.testing.assert_close(result,ref)
    torch.testing.assert_close(torch.autograd.grad(result,(a,b)),
                               torch.autograd.grad(ref,(a,b)))
    for options in [dict(block=1.5),dict(block=True),
                    dict(temperature=1e-60),dict(temperature=1e50)]:
        with pytest.raises(ValueError):
            clip_loss(parts,**options)


def test_boundary_and_tied_gradients():
    x = torch.eye(8)
    loss = clip_loss([(x,-x)],temperature=torch.finfo(torch.float32).tiny)
    assert torch.isfinite(loss)
    z = torch.zeros(2,2,requires_grad=True)
    symmetric_ce(z).backward()
    torch.testing.assert_close(z.grad,torch.tensor([[-.25,.25],[.25,-.25]]))
