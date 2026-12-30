import torch
import pytest
from solution import *

@pytest.mark.parametrize("ignored",[True,False])
def test_no_live_targets(ignored):
    z=torch.eye(2,requires_grad=True)
    logits=torch.randn(2,2,4,requires_grad=True)
    labels=torch.full((2,2),-100 if ignored else 999)
    loss,terms=vision_language_alignment_loss(z,z,logits,labels,torch.full((2,2),int(ignored)))
    assert loss.isfinite() and terms["caption_loss"]==0
    loss.backward()
    assert logits.grad is not None and (logits.grad==0).all()

def test_live_denominator_only():
    z=torch.eye(2)
    p=torch.zeros(2,2,3)
    _,info=vision_language_alignment_loss(z,z,p,torch.tensor([[0,-100],[1,-100]]),torch.ones(2,2))
    assert info["caption_loss"]==pytest.approx(1.0986122887)


def test_hard_negatives_rank_each_direction_and_keep_gradients():
    # Each text is unit length. With these images the score matrix is text.T.
    images = torch.eye(3, requires_grad=True)
    text = torch.tensor([[.80, .60, .00], [.48, .36, .80], [.00, .28, .96]],
                        requires_grad=True)
    logits = torch.zeros(3, 2, 2, requires_grad=True)
    labels = torch.tensor([[0, 1], [1, -100], [999, 0]])
    mask = torch.tensor([[1, 1], [1, 1], [0, 1]])
    criterion = VisionLanguageAlignmentLoss(
        .5, 2., .75, hard_negative_k=1, caption_reduction="batch_mean"
    )
    loss, info = criterion(images, text, logits, labels, mask)
    scores = images @ text.T / .5
    rows = torch.arange(3)
    # For two candidates CE = log(1 + exp(negative - positive)).
    i2t = torch.nn.functional.softplus(scores[rows, [1, 0, 1]] - scores.diag()).mean()
    t2i = torch.nn.functional.softplus(scores[[1, 2, 1], rows] - scores.diag()).mean()
    caption = -logits.log_softmax(-1)[[0, 0, 1, 2], [0, 1, 0, 1], [0, 1, 1, 0]].sum() / 3
    assert info["i2t_loss"] == pytest.approx(i2t.item())
    assert info["t2i_loss"] == pytest.approx(t2i.item())
    assert info["caption_loss"] == pytest.approx(caption.item())
    expected = i2t + t2i + .75 * caption
    torch.testing.assert_close(loss, expected)
    inputs = (images, text, logits)
    torch.testing.assert_close(torch.autograd.grad(loss, inputs),
                               torch.autograd.grad(expected, inputs))


@pytest.mark.parametrize("batch,k", [(1, 1), (3, 2), (3, 10), (4, 2)])
def test_negative_count_saturates_at_available_pairs(batch, k):
    import math
    # All similarities tie, so CE is log(number of retained candidates).
    z = torch.ones(batch, 1)
    logits = torch.empty(batch, 0, 2, requires_grad=True)
    labels = torch.empty(batch, 0, dtype=torch.long)
    loss, info = vision_language_alignment_loss(
        z, z, logits, labels, labels, hard_negative_k=k, caption_reduction="batch_mean"
    )
    assert info["caption_loss"] == 0
    assert loss.item() == pytest.approx(math.log(min(batch, 1 + k)))
    loss.backward()
    assert logits.grad is not None


@pytest.mark.parametrize("options", [
    {"hard_negative_k": 0}, {"hard_negative_k": -1}, {"hard_negative_k": 1.5},
    {"hard_negative_k": True}, {"caption_reduction": "sum"},
])
def test_reject_invalid_options(options):
    z = torch.eye(2)
    with pytest.raises(ValueError):
        vision_language_alignment_loss(
            z, z, torch.zeros(2, 2, 2), z.long(), z, **options
        )


def test_amp_step_unscales_and_skips_overflow():
    # A two-class linear caption head starts with equal probabilities.
    weight = torch.nn.Parameter(torch.zeros(2, 2))
    optimizer = torch.optim.SGD([weight], lr=1.)
    scaler = torch.amp.GradScaler("cpu", init_scale=8., growth_interval=1)
    images = torch.eye(2)
    labels = torch.tensor([[0], [1]])
    mask = torch.ones_like(labels)
    seen = []
    weight.register_hook(lambda grad: seen.append(grad.clone()))
    weight.grad = torch.ones_like(weight)  # must be cleared on entry
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, info = vision_language_alignment_loss(
            images, images, (images @ weight)[:, None, :], labels, mask
        )
    assert loss.dtype == torch.float32 and info["total_loss"] == loss.item()
    scaled_alignment_step(loss, optimizer, scaler)
    expected = torch.tensor([[-.25, .25], [.25, -.25]])
    torch.testing.assert_close(seen[0], 8. * expected)
    torch.testing.assert_close(weight.grad, expected)
    torch.testing.assert_close(weight, -expected)
    assert scaler.get_scale() == 16.

    before = weight.detach().clone()
    scaled_alignment_step(weight.sum() * float("inf"), optimizer, scaler)
    torch.testing.assert_close(weight, before)
    assert scaler.get_scale() == 8.


def test_temperature_unrepresentable_in_work_dtype():
    x = torch.eye(2)
    labels = torch.tensor([[0], [1]])
    with pytest.raises(ValueError, match="temperature"):
        vision_language_alignment_loss(x, x, torch.zeros(2,1,2), labels,
                                       torch.ones_like(labels), temperature=1e-60)
