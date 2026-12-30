import torch
import pytest
from solution import *

def test_second_negative_changes_loss():
    import math
    z=torch.eye(3,requires_grad=True)
    model=CrossModalRetrieval(nn.Identity(),nn.Identity(),1.,1)
    one,_=model.compute_retrieval_loss(z,z)
    model.num_hard_negatives=9
    two,metrics=model.compute_retrieval_loss(z,z)
    assert one.item()==pytest.approx(math.log1p(math.exp(-1)))
    assert two.item()==pytest.approx(math.log1p(2*math.exp(-1)))
    assert two>one and metrics["t2i_R@1"]==metrics["i2t_R@10"]==1
    two.backward()
    assert z.grad.isfinite().all()

def test_off_diagonal_labels():
    model=CrossModalRetrieval(nn.Identity(),nn.Identity())
    mask=model.mine_hard_negatives(torch.eye(2),torch.tensor([1,0]))
    assert torch.equal(mask,torch.eye(2,dtype=torch.bool))
    loss,_=model.compute_retrieval_loss(torch.ones(1,1),torch.ones(1,1))
    assert loss.item()==0


@pytest.mark.parametrize("bad", [0., float("nan"), float("inf")])
def test_undefined_cosine(bad):
    m = CrossModalRetrieval(nn.Identity(), nn.Identity())
    z = torch.tensor([[1., 0.], [0., bad]], dtype=torch.float16)
    for encode in [m.encode_images, m.encode_texts]:
        with pytest.raises(ValueError, match="norm"):
            encode(z)


def test_half_precision_and_stable_ranking():
    m = CrossModalRetrieval(nn.Identity(), nn.Identity(), temperature=1e-5)
    x = torch.tensor([[65504., 65504.], [65504., -65504.]], dtype=torch.float16)
    h = m.encode_images(x)
    torch.testing.assert_close(h.norm(dim=-1), torch.ones(2))
    assert m.compute_similarity(h.half(), h.half()).isfinite().all()
    assert cross_modal_retrieval_loss(h.half(), h.half(), 1e-5).isfinite()
    idx, _ = m.retrieve(h[:1], h[:1].repeat(3, 1), 2)
    assert idx.tolist() == [[0, 1]]
    for labels in (torch.tensor([0., 1.]), torch.tensor([-1, 1])):
        with pytest.raises(ValueError):
            m.mine_hard_negatives(torch.eye(2), labels)
