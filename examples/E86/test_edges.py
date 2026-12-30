import math
import pytest
import torch
from solution import pair_loss


def test_bias_and_row_without_any_positives():
    scores = torch.full((2, 3), math.log(3), requires_grad=True)
    mask = torch.tensor([[True, True, False], [False] * 3])
    first = pair_loss(scores[:1], mask[:1])
    grad, = torch.autograd.grad(first, scores)
    torch.testing.assert_close(grad[0], torch.tensor([-.25, -.25, .75]))
    loss = pair_loss(scores, mask)
    assert loss.item() == pytest.approx((2 * math.log(4/3) + 4 * math.log(4)) / 2)
    loss.backward()
    torch.testing.assert_close(scores.grad[1], torch.full((3,), 3/8))
