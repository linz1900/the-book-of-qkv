import pytest
import torch
from solution import attention


def test_move_nan_across_valid_boundary():
    q = torch.zeros(1, 1, 2, 1)
    v = torch.tensor([2., float("nan")]).view_as(q)
    mask = torch.tensor([[True, False]])
    got = attention(q, q, v, mask)
    assert got.flatten().tolist() == [2., 0.]
    mask[0, 1] = True
    with pytest.raises(FloatingPointError):
        attention(q, q, v, mask)


def test_invalid_final_query_in_second_request():
    q = torch.zeros(2, 2, 2, 1)
    v = torch.tensor([2., 6.]).view(1, 1, 2, 1).expand_as(q)
    out = attention(q, q, v, torch.tensor([[True, True], [True, False]]))
    assert out[:, :, -1, 0].tolist() == [[4., 4.], [0., 0.]]
