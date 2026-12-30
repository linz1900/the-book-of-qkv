import torch
import pytest
from solution import PatchEmbedding


def test_grid_indices_and_dimensions():
    with pytest.raises(ValueError):
        PatchEmbedding(1,2.5,1,6)
    layer = PatchEmbedding(1,2,1,6)
    with torch.no_grad():
        layer.project.weight.zero_()
        layer.project.weight[0,0] = 1
        layer.project.bias.zero_()
        layer.position.weight.zero_()
    x = torch.arange(1.,25.).reshape(1,1,4,6)
    out = layer(x).flatten()
    for i,value in enumerate(out):
        r,c = divmod(i,3)
        assert value == x[0,0,2*r,2*c]
