import pytest
import torch
from solution import diverse_beam_search


def test_merging_groups_changes_minimum_first_token_count():
    x=torch.tensor([[0.,2.,1.]])
    assert diverse_beam_search(x,4,2,1.,1)[0].shape==(1,4,1)
    with pytest.raises(ValueError):
        diverse_beam_search(x,4,2,0.,1)
