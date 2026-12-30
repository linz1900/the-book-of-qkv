import math
import pytest
import torch
from solution import apply_rotary_pos_emb, apply_rotary_pos_emb_explicit


@pytest.mark.parametrize("rotate", [apply_rotary_pos_emb, apply_rotary_pos_emb_explicit])
def test_cached_key_exposes_a_joint_reset(rotate):
    x = torch.tensor([1., 0.]).reshape(1, 1, 1, 2)

    def step(index):
        return rotate(x, x, torch.tensor([[index]]))

    _, old = step(4)
    for index in (5, 0):
        query, key = step(index)
        assert (query * key).sum().item() == pytest.approx(1)
        score = (query * old).sum().item()
        assert score == pytest.approx(math.cos(index - 4), abs=1e-6)
    batch = x.repeat(2, 1, 1, 1)
    q, _ = rotate(batch, batch, torch.tensor([[0], [2047]]))
    assert q[:, 0, 0, 0].tolist() == pytest.approx([1., math.cos(2047)], abs=1e-6)
    with pytest.raises(IndexError):
        rotate(batch, batch, torch.tensor([[0], [2048]]))
