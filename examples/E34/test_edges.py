import numpy as np
import pytest
from solution import axial


def test_unsorted_coordinates_use_distinct_inverse_maps():
    x = np.tile([1., 0.], 12).reshape(1, 1, 4, 6)
    coords = [(1, 2), (0, 2), (1, 2), (1, 0)]
    q, k = axial(x, 2*x, coords, (2, 4))
    np.testing.assert_array_equal(k, 2*q)
    for output, (row, col) in zip(q[0, 0], coords):
        angles = np.array([row, col, col / 100])
        np.testing.assert_allclose(output[::2], np.cos(angles))
        np.testing.assert_allclose(output[1::2], np.sin(angles))
    np.testing.assert_array_equal(q[0, 0, 0], q[0, 0, 2])
    with pytest.raises(ValueError):
        axial(x, x, [(0, 2**31)] * 4, (2, 4))
