import pytest
import torch
from solution import CopyHead, previous_targets


def test_current_token_is_not_its_own_target():
    x = torch.tensor([[2, 5, 1, 7]])
    targets = previous_targets(x, 3)
    assert targets.tolist() == [[2, 5, 1]]
    assert not (x[:, -3:] == targets).any()


def test_table_overflow_does_not_pollute_cache():
    model = CopyHead("table")
    x = torch.zeros(1, 128, dtype=torch.long)
    before = model(x)
    with pytest.raises(IndexError):
        model(torch.zeros(1, 129, dtype=torch.long))
    assert list(model.cache) == [128]
    torch.testing.assert_close(model(x), before)
