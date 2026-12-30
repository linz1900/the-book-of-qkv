import pytest
import torch
from solution import PerplexityCalculator


@pytest.mark.parametrize("row", [[-torch.inf,-torch.inf],[torch.inf,0.],[torch.nan,0.]])
def test_ignored_and_scored_nonfinite_rows(row):
    z = torch.tensor([[row]],requires_grad=True)
    p = PerplexityCalculator()
    with pytest.raises(ValueError):
        p.compute(z,torch.tensor([[0]]))
    empty = p.compute_loss(z,torch.tensor([[-100]]))
    empty.backward()
    assert empty == 0 and torch.equal(z.grad,torch.zeros_like(z))
