import pytest, torch
from solution import MultiResolutionVisionEncoder as Encoder

@pytest.mark.parametrize('r',[float('inf'),True,2.5])
def test_sizes(r):
    with pytest.raises(ValueError):
        Encoder._encode_scales(torch.ones(1,1,2,3),[r],None,1)
