from solution import AudioVisualFusion
import pytest
def test_bad_heads():
    with pytest.raises(ValueError): AudioVisualFusion(3,4,hidden_dim=7,num_heads=2)
