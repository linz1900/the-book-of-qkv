import torch
from torch import nn
from solution import MultiResolutionVisionEncoder


class PatchMean(nn.Module):
    def forward(self, image):
        return nn.functional.avg_pool2d(image, 16, 16).flatten(2).transpose(1, 2)


def test_strip_crosses_large_grid_midpoint():
    encoder = MultiResolutionVisionEncoder(PatchMean(), 1, 64, "average")
    for height in [2, 3]:
        image = torch.ones(1, 1, height, 1024)
        y = encoder(image, [1024]).reshape(8, 8)
        torch.testing.assert_close(y[:4], torch.full((4, 8), (height - 1) / 16))
        torch.testing.assert_close(y[4:], torch.full((4, 8), 1 / 16))
    assert PatchMean()(torch.ones(1, 1, 336, 336)).shape == (1, 441, 1)


def test_default_patch_size_and_target_domain():
    import pytest
    from solution import SimpleViTEncoder
    x = torch.ones(1, 3, 16, 16)
    for size, target in [(15, 1), (34, 1), (16, 2.5), (16, True)]:
        with pytest.raises(ValueError):
            model = MultiResolutionVisionEncoder(SimpleViTEncoder(4), 4, target, "average")
            model(x, [size])
