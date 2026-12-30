import torch,pytest
from solution import TemperatureSampler

def test_invalid_parameters():
    for kwargs in [{"top_k":0},{"top_p":-1},{"temperature":float("inf")}]:
        with pytest.raises(ValueError):
            TemperatureSampler(**kwargs)
