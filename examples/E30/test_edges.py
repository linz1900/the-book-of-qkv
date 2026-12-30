import math
import pytest
import torch
from solution import rotate_chunk


@pytest.mark.parametrize("step", [math.pi / 2, 1.])
def test_empty_chunk_can_hide_a_whole_turn(step):
    x = torch.tensor([1., 0.]).repeat(2, 1, 4, 1)
    mask = torch.tensor([[0, 0, 0, 0], [0, 1, 0, 1]], dtype=torch.bool)
    y, k, start = rotate_chunk(x, x, mask, torch.tensor([4, 4]), step=step)
    assert start.tolist() == [4, 6]
    assert not y[0].any() and not k[0].any()
    u = x[:, :, :1]
    z, _, done = rotate_chunk(u, u, torch.ones(2, 1, dtype=torch.bool), start, step=step)
    expected = torch.tensor([math.cos(4 * step), math.cos(6 * step)])
    torch.testing.assert_close(z[:, 0, 0, 0], expected)
    assert done.tolist() == [5, 7]
