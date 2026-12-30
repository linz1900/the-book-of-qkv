import math
import pytest
import torch
from solution import mirostat_step, mirostat_sampling, _bits, _candidates
from archive_variant import archived_rule


def test_paper_and_old_exercise_disagree():
    x = torch.tensor([[.9, .1]], dtype=torch.double).log()
    new, trace = mirostat_sampling(x, 2**1.5, 2, initial_mu=3., eos_token_id=-1)
    old, _ = archived_rule(x, 1.5, 1, initial_mu=3., eos_token_id=-1)
    assert new[0, 0] == 0 and old.item() == 1
    assert trace[0, 1].item() == pytest.approx(3 - (-math.log2(.9) - 1.5))


def test_boundary_and_empty_candidate_policy():
    x = torch.log(torch.tensor([[.5, .25, .125, .125], [.75, .25, 0., 0.]],
                               dtype=torch.double))
    assert _candidates(_bits(x), torch.tensor([2., -10.])).tolist() == [
        [True, True, False, False], [True, False, False, False]]
    tokens, trace = mirostat_sampling(x, 4., 0)
    assert tokens.shape == trace.shape == (2, 0)


def test_live_context_and_frozen_eos():
    x = torch.tensor([[0., -torch.inf], [-torch.inf, 0.]])
    ids, mu = mirostat_step(x, 2, 1.)
    ids2, mu2 = mirostat_step(x.flip(-1), mu, 1.)
    assert (ids != ids2).all() and mu2.tolist() == [4., 4.]
    ids, history = mirostat_sampling(x, 2., 4, eos_token_id=0)
    assert ids.tolist() == [[0]*4, [1]*4]
    assert history.tolist() == [[2., 3., 3., 3.], [2., 3., 4., 5.]]


@pytest.mark.parametrize("v", [float("nan"), float("inf"), -float("inf")])
def test_reject_invalid_rows(v):
    with pytest.raises(ValueError):
        mirostat_step(torch.tensor([[v]]), 1., 1.)


def test_perplexity_and_target_are_distinct():
    x = torch.zeros(1, 16)
    _, history = mirostat_sampling(x, 4., 2, eos_token_id=-1)
    assert history.tolist() == [[4., 2.]]
    with pytest.raises(ValueError):
        mirostat_sampling(x, .99, 3)
