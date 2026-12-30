import pytest, torch
from solution import DecoderBlock

@pytest.mark.parametrize("dims", [(-2, 1, 4), (0, 1, 4), (2, 0, 4), (2., 1, 4), (2, 1, 4.)])
def test_check_dimensions_before_layer_construction(dims):
    with pytest.raises(ValueError):
        DecoderBlock(*dims)

def test_invalid_input_width():
    with pytest.raises(ValueError):
        DecoderBlock(2, 1, 4)(torch.ones(1, 1, 3))
