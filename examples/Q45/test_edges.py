import numpy as np
from solution import ShardedAdam


def test_rank_without_state_contributes_data():
    opt = ShardedAdam([10., 20.], 3, lr=1., eps=1.)
    copies = opt.update([[1, 0], [1, 0], [-5, 6]])
    assert len(copies) == 3
    assert all(not a.size for a in opt.shards[2])
    expected = [10.5, 58 / 3]
    for row in copies:
        np.testing.assert_allclose(row, expected)
    copies[0][0] = 77
    for row in (*copies[1:], opt.gather()):
        np.testing.assert_allclose(row, expected)
