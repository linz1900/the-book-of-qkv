import numpy as np
import pytest
from solution import LinearWrapper


@pytest.mark.parametrize("mode", ["dp", "fsdp"])
def test_single_sample_on_rank_zero(mode):
    layer = LinearWrapper([[1, 2], [3, 4]], 2, mode=mode, sizes=[0, 4])
    empty = (np.empty((0, 2)), np.empty((0, 2)))
    layer.step([([[1, 2]], [[4, 10]]), empty], lr=.1)
    before = layer.gather()
    np.testing.assert_allclose(before, [[.9, 1.8], [2.9, 3.8]])
    with pytest.raises(ValueError):
        layer.step([empty, empty], lr=.1)
    np.testing.assert_array_equal(layer.gather(), before)
