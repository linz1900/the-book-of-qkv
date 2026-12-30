import pytest
from solution import GenerationConfig

@pytest.mark.parametrize("name", ["temperature", "repetition_penalty", "top_p"])
@pytest.mark.parametrize("v", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite(name, v):
    with pytest.raises(ValueError):
        GenerationConfig(**{name: v}).validate()

@pytest.mark.parametrize("name", ["max_length","min_length","num_beams","top_k","batch_size","eos_token_id","pad_token_id"])
def test_integer_controls(name):
    for v in (1.5, True):
        with pytest.raises(ValueError):
            GenerationConfig(**{name: v}).validate()
