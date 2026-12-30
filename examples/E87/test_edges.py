import math

import pytest
import torch
from solution import vision_language_alignment_loss


@pytest.mark.parametrize("mode,multiplier,g", [("token_mean", 4., 1.5), ("batch_mean", 2.5, .75)])
def test_one_ignored_token_changes_weighted_gradient(mode, multiplier, g):
    x = torch.ones(2, 1)
    z = torch.zeros(2, 1, 2, requires_grad=True)
    ids = torch.tensor([[0], [-100]])
    loss, _ = vision_language_alignment_loss(
        x, x, z, ids, torch.ones_like(ids), lambda_caption=3., caption_reduction=mode)
    assert loss.item() == pytest.approx(multiplier * math.log(2))
    loss.backward()
    torch.testing.assert_close(z.grad, torch.tensor([[[-g, g]], [[0., 0.]]]))
