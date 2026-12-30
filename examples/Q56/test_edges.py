import torch
from solution import FusedDecoder


def test_answer_edit_changes_target_but_not_predicting_row():
    torch.manual_seed(41)
    layer = FusedDecoder(limit=4)
    image = torch.randn(3, 2, 4)
    scores, _, _, loss = layer(torch.tensor([1, -1, 2]), image)
    changed, _, _, new_loss = layer(torch.tensor([1, -1, 3]), image)
    torch.testing.assert_close(changed[:3], scores[:3])
    torch.testing.assert_close(new_loss - loss, scores[2, 2] - scores[2, 3])
    grad, = torch.autograd.grad(loss, scores)
    expected = torch.zeros_like(scores)
    expected[2] = scores[2].softmax(0)
    expected[2, 2] -= 1
    torch.testing.assert_close(grad, expected)
