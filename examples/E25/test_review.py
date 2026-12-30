import torch, pytest
from solution import TransformerBlock

def test_population_deviation_and_zero_heads():
    block = TransformerBlock(1, 1, 2, dropout=0.)
    _, metrics = block(torch.ones(1, 1, 1))
    assert metrics["output_std"] == 0.
    with pytest.raises(AssertionError):
        TransformerBlock(1, 0, 2)
