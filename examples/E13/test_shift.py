import torch
from solution import PerplexityCalculator, next_token_pairs


def test_stride_two():
    labels = torch.tensor([[0, 1, 2, 3], [-100, -100, 4, 5]])
    scores = torch.zeros(2, 4, 6, dtype=torch.double)
    x, y = next_token_pairs(scores, labels)
    assert y.ne(-100).sum(1).tolist() == [3, 2]
    assert (labels.ne(-100).sum(1)-1).tolist() == [3, 1]
    stats = PerplexityCalculator().compute(x, y)
    assert stats.num_tokens == 5
    assert abs(stats.perplexity - 6) < 1e-10


def test_doc_boundary_and_no_mutation():
    labels = torch.tensor([[0, 1, 2, 3, -100]])
    docs = torch.tensor([[0, 0, 1, 1, -1]])
    x, y = next_token_pairs(torch.zeros(1, 5, 4), labels, docs)
    assert y.tolist() == [[1, -100, 3, -100]]
    assert labels[0, 2] == 2
    assert PerplexityCalculator().compute(x, y).num_tokens == 2


def test_packed_group_ownership():
    # Two predictable transitions, each with a different target probability.
    labels = torch.tensor([[0, 1, 0, 1, -100]])
    docs = torch.tensor([[0, 0, 1, 1, -1]])
    p = torch.tensor([[[.5, .5], [.8, .2], [.75, .25],
                       [.4, .6], [.6, .4]]], dtype=torch.float64)
    x, y = next_token_pairs(p.log(), labels, docs)
    calc = PerplexityCalculator()
    groups = calc.compute_per_sequence_perplexity(x, y, document_ids=docs[:, :-1])
    assert len(groups) == 2
    assert abs(groups[0]-2.) < 1e-10 and abs(groups[1]-4.) < 1e-10
    assert abs(calc.compute(x, y).perplexity-8**.5) < 1e-10


def test_ignored_row_has_zero_finite_gradient():
    logits = torch.tensor([[[0., 0.], [-torch.inf, -torch.inf]]], requires_grad=True)
    labels = torch.tensor([[0, -100]])
    loss = PerplexityCalculator().compute_loss(logits, labels)
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.tensor([[[-.5, .5], [0., 0.]]]))


def test_trailing_singleton_document():
    calc = PerplexityCalculator()
    scores = torch.zeros(1, 5, 2, dtype=torch.double)
    docs = torch.tensor([[2, 2, 2, 2, 7]])
    x, y = next_token_pairs(scores, torch.zeros_like(docs), docs)
    assert len(calc.compute_per_sequence_perplexity(x, y, document_ids=docs[:, :-1])) == 1
    y_full = torch.cat([y, torch.full_like(docs[:, -1:], -100)], dim=1)
    groups = calc.compute_per_sequence_perplexity(scores, y_full, document_ids=docs)
    assert groups[1] is None and abs(groups[0] - 2.) < 1e-10
