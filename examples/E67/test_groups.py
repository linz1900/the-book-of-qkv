"""Diverse beam search: regression and small scalar reference checks."""
import pytest
import torch
from solution import diverse_beam_search


def test_finished_cost_is_never_reset_or_extended():
    x = torch.tensor([[-torch.inf, 1.5, 1., -2., -3.]])
    s, v = diverse_beam_search(x, 2, 1, 0., 5, 1.)
    assert any(row.tolist() == [2, 0, 0, 0, 0] for row in s[0])
    lp = x.log_softmax(-1)[0]
    for path, score in zip(s[0], v[0]):
        valid = path[path != 0]
        torch.testing.assert_close(score, lp[valid].mean())
        assert score < 0


def test_penalty_changes_selection_not_reported_model_score():
    x = torch.tensor([[-torch.inf, 3., -8., 2.7]])
    s, v = diverse_beam_search(x, 2, 2, 0.5, 1)
    assert s[0, :, 0].tolist() == [1, 3]
    torch.testing.assert_close(v[0], x.log_softmax(-1)[0, [1, 3]])


def test_zero_penalty_equals_a_single_group():
    x = torch.tensor([[0., 3., 1., 2., -1., 4.]])
    plain = diverse_beam_search(x, 4, 1, 0., 5)
    grouped = diverse_beam_search(x, 4, 2, 0., 5)
    for a, b in zip(plain, grouped):
        torch.testing.assert_close(a, b)


def test_repeated_token_penalized_only_once_across_earlier_groups():
    x = torch.tensor([[-torch.inf, 4., -1., 2.5]])
    s, _ = diverse_beam_search(x, 3, 3, 1., 2)
    assert s.eq(1).all()


def test_parent_paths_match_independent_scalar_search():
    # Enumerate candidates from immutable prefixes, unlike the tensor version.
    x = torch.tensor([[-5., 2.7, 2.55, 3.26, 1.8, 0.6]], dtype=torch.float64)
    width = 3
    lp = x[0].log_softmax(-1).tolist()
    groups = [[((), 0., 0.)] for _ in range(2)]
    for step in range(4):
        seen = set()
        for g, paths in enumerate(groups):
            options = []
            for prefix, rank, raw in paths:
                if prefix and prefix[-1] == 2:
                    options.append((prefix, rank, raw, None))
                    continue
                for i in range(1, len(lp)):
                    options.append((prefix+(i,), rank+(lp[i]-0.9*(i in seen)), raw+lp[i], i))
            winners = sorted(options, key=lambda v: -v[1])[:width]
            seen.update(t for *_, t in winners if t is not None)
            groups[g] = [w[:3] for w in winners]
    s, v = diverse_beam_search(x, 6, 2, 0.9, 4)
    for g, paths in enumerate(groups):
        expected = sorted([(p+(0,)*(4-len(p)), r/len(p)) for p, _, r in paths],
                          key=lambda item: -item[1])
        for j, (path, score) in enumerate(expected):
            assert s[0, g*width+j].tolist() == list(path)
            assert v[0, g*width+j].item() == pytest.approx(score)


def test_invalid_group_parameters():
    x = torch.tensor([[-1., 3., 1., 2., 4.]])
    for n in (0, 3):
        with pytest.raises(ValueError):
            diverse_beam_search(x, 4, n, 1., 3)


def test_no_pad_selected_after_float32_overflow():
    for x,g,p in [([0.,4.,3.,2.,1.],2,1.e39),([0.,3.e38,-3.e38],1,0.)]:
        ids,sc=diverse_beam_search(torch.tensor([x]),2,g,p,1)
        assert ids.flatten().tolist()==[1,2] and sc.isfinite().all()
