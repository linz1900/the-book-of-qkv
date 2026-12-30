import numpy as np
from solution import assemble, reconstruct


def test_single_channel_error_on_rectangular_grid():
    image = np.zeros((32, 48, 2))
    order = [5, 2, 0, 1, 3, 4]

    def encode(patches, ids):
        assert ids.tolist() == order[:5] and patches.shape == (5, 512)
        return patches

    def decode(codes, coords, hidden):
        assert coords[hidden].tolist() == [[1, 1]]
        codes[hidden, 1] = 8
        return codes

    pred, mask, mse = reconstruct(image, .25, encode, decode, order=order)
    assert np.flatnonzero(mask).tolist() == [4]
    full = assemble(pred, 32, 48)
    assert np.argwhere(full != 0).tolist() == [[16, 16, 1]]
    assert mse == 1 / 8
