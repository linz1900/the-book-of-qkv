"""Regression suite for the patched Q42 calculator."""
import math

import pytest
import torch

from solution import PerplexityCalculator


def logits_for(*probs):
    p = torch.tensor(probs, dtype=torch.float64)
    return torch.stack((p, 1-p), dim=-1).log().unsqueeze(0)


@pytest.mark.parametrize("shape", [(1, 3), (2, 0), (0, 3), (0, 0)])
def test_no_valid_targets(shape):
    calc = PerplexityCalculator()
    x = torch.zeros((*shape, 2), requires_grad=True)
    y = torch.full(shape, -100)
    stats = calc.compute(x, y, True, True)
    assert (stats.loss, stats.perplexity, stats.num_tokens) == (None, None, 0)
    assert stats.sequence_perplexities == [None] * shape[0]
    assert stats.token_perplexities.shape == y.shape
    assert stats.token_perplexities.count_nonzero().item() == 0
    loss = calc.compute_loss(x, y)
    assert loss.item() == 0.0
    loss.backward()
    assert x.grad is not None and not x.grad.count_nonzero()
    assert calc.aggregate_statistics(stats.sequence_perplexities) == {}


def test_two_documents_in_one_row():
    calc = PerplexityCalculator()
    x = logits_for(0.5, 0.125)
    y = torch.tensor([[0, 0]])
    docs = torch.tensor([[12, 4]])
    assert calc.compute_per_sequence_perplexity(x, y) == pytest.approx([4])
    result = calc.compute(x, y, True, True, document_ids=docs)
    assert result.sequence_perplexities == pytest.approx([2, 8])
    assert result.perplexity == pytest.approx(4)
    assert result.token_perplexities.tolist()[0] == pytest.approx([2, 8])


def test_row_local_ids_and_empty_document():
    calc = PerplexityCalculator(ignore_index=999)
    x = torch.cat((logits_for(0.5, 0.25, 0), logits_for(0.125, 0, 0)))
    y = torch.tensor([[0, 0, 999], [0, 999, 999]])
    docs = torch.tensor([[7, 7, 2], [7, -1, -1]])
    d = calc.compute_per_sequence_perplexity(x, y, document_ids=docs)
    assert d[0] == pytest.approx(math.sqrt(8)) and d[1] is None
    assert d[2] == pytest.approx(8)
    assert calc.aggregate_statistics(d)["count"] == 2
    tokens = calc.compute_per_token_perplexity(x, y)
    assert tokens[y == 999].count_nonzero().item() == 0
    assert calc.compute(x, y).perplexity == pytest.approx(4)


def test_weight_by_valid_tokens_across_batches():
    calc = PerplexityCalculator()
    a = calc.compute(logits_for(0.5, 0.5, 0.5), torch.tensor([[0, 0, 0]]))
    b = calc.compute(logits_for(0.125, 0), torch.tensor([[0, -100]]))
    empty = calc.compute(logits_for(0), torch.tensor([[-100]]))
    result = calc.aggregate_batches([a, b, empty])
    assert result.num_tokens == 4
    assert result.loss == pytest.approx(math.log(64)/4)
    assert result.perplexity == pytest.approx(64**0.25)
    assert calc.aggregate_batches([empty]).perplexity is None
    assert calc.aggregate_batches([]).loss is None


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_reduction_and_noncontiguous_logits(reduction):
    calc = PerplexityCalculator(reduction=reduction)
    x = torch.zeros(2, 3, 2).transpose(0, 1)
    y = torch.tensor([[0, 0, -100], [0, -100, 0]]).t()
    result = calc.compute(x, y, return_per_sequence=True)
    assert result.num_tokens == 4
    assert result.perplexity == pytest.approx(2)
    loss = calc.compute_loss(x, y)
    if reduction == "none":
        assert loss.shape == (6,)
        assert loss.sum().item() == pytest.approx(4*math.log(2))
    else:
        assert loss.item() == pytest.approx(math.log(2)*(4 if reduction == "sum" else 1))


def test_infinite_loss_is_distinct_from_missing():
    calc = PerplexityCalculator()
    result = calc.compute(logits_for(0), torch.tensor([[0]]), True, True)
    assert result.loss == result.perplexity == math.inf
    assert result.num_tokens == 1
    assert result.sequence_perplexities == [math.inf]


def test_large_finite_perplexity_and_half_precision():
    calc = PerplexityCalculator()
    x = torch.tensor([[[0., 100.]]], dtype=torch.float16)
    result = calc.compute(x, torch.tensor([[0]]), True, True)
    assert result.perplexity == pytest.approx(math.exp(100))
    assert result.token_perplexities.item() == pytest.approx(math.exp(100))


def test_missing_or_misaligned_document_ids():
    calc = PerplexityCalculator()
    x, y = logits_for(0.5), torch.tensor([[0]])
    for bad in (torch.tensor([[-1]]), torch.tensor([[9, 1]])):
        with pytest.raises(ValueError):
            calc.compute(x, y, return_per_sequence=True, document_ids=bad)
