import pytest
import torch
from solution import apply_rotary_pos_emb, apply_rotary_pos_emb_explicit


@pytest.mark.parametrize("rotate", [apply_rotary_pos_emb, apply_rotary_pos_emb_explicit])
def test_chunks_and_domain(rotate):
    torch.manual_seed(300)
    q, k = torch.randn(2, 2, 3, 9, 4)
    positions = torch.tensor([[3, 4], [7, 8]])
    full = rotate(q, k, torch.arange(9).expand(2, -1), 9)
    select = lambda x: torch.stack([x[0, :, 3:5], x[1, :, 7:9]])
    chunk = rotate(select(q), select(k), positions, 9)
    for actual, original in zip(chunk, full):
        torch.testing.assert_close(actual, select(original))
    twice = rotate(*chunk, positions, 9)
    assert not torch.allclose(twice[1], chunk[1])
    unit = torch.tensor([[[[1., 0.]]]])
    for pos in (-1, 9):
        with pytest.raises(IndexError):
            rotate(unit, unit, torch.tensor([[pos]]), 9)
    for ids in (torch.tensor([[.5]]), torch.tensor([1])):
        with pytest.raises(ValueError):
            rotate(unit, unit, ids, 9)
    torch.testing.assert_close(rotate(unit, unit, torch.tensor([[0]]), 9)[0], unit)
