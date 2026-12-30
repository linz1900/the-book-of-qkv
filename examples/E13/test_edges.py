import math
import pytest
import torch
from solution import PerplexityCalculator


def test_overflowing_document_retains_finite_loss_for_pooling():
    x = torch.tensor([[[0., 800.], [0., -torch.inf]]], dtype=torch.double)
    y = torch.tensor([[0, 0]])
    calc = PerplexityCalculator()
    packed = calc.compute(x, y, return_per_sequence=True, document_ids=torch.tensor([[1, 2]]))
    assert packed.sequence_perplexities == [math.inf, 1.]
    assert calc.aggregate_statistics(packed.sequence_perplexities)["count"] == 1
    batches = [calc.compute(x[:, i:i+1], y[:, i:i+1]) for i in range(2)]
    for stats in (packed, calc.aggregate_batches(batches)):
        assert stats.num_tokens == 2
        assert stats.perplexity == pytest.approx(math.exp(400))
    masked = calc.compute(x, torch.tensor([[-100, 0]]))
    assert (masked.num_tokens, masked.perplexity) == (1, 1.)


def test_finite_document_summary_near_float64_limits():
    summary = PerplexityCalculator().aggregate_statistics
    p = math.exp(400)
    assert summary([p, 1.])["std"] == pytest.approx((p - 1.) / 2)
    largest = math.exp(709.7)
    result = summary([largest, largest])
    assert result["mean"] == result["median"] == largest
    assert result["std"] == 0.
    assert summary([1., 1., largest])["median"] == 1.


@pytest.mark.parametrize("dtype,loss", [(torch.float32, 2e38), (torch.float64, 1e308)])
def test_mean_loss_stays_finite_if_sum_overflows(dtype, loss):
    calc = PerplexityCalculator()
    x = torch.tensor([[[0., loss]], [[0., loss]]], dtype=dtype, requires_grad=True)
    y = torch.zeros(2, 1, dtype=torch.long)
    parts = [calc.compute(a[None], b[None]) for a, b in zip(x, y)]
    for report in [calc.compute(x, y), calc.aggregate_batches(parts)]:
        assert report.loss == pytest.approx(loss)
        assert report.perplexity == math.inf
    mean = calc.compute_loss(x, y)
    assert mean.item() == pytest.approx(loss)
    mean.backward()
    torch.testing.assert_close(x.grad, x.new_tensor([[[-.5, .5]], [[-.5, .5]]]))
