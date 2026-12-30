import pytest
import torch
from torch import nn
import torch.nn.functional as F

from solution import (
    MultiResolutionVisionEncoder,
    SimpleViTEncoder,
    create_multi_resolution_encoder,
    multi_resolution_encode,
)

@pytest.mark.parametrize("n",[1,7,128,256])
def test_exact_output_and_gradient(n):
    model=MultiResolutionVisionEncoder(nn.Identity(),8,n,"average")
    x=torch.randn(2,16,8,requires_grad=True)
    z=model._align_features(x,n)
    assert z.shape==(2,n,8)
    z.sum().backward()
    assert x.grad.isfinite().all()

def test_reuse_different_scale_counts():
    model=create_multi_resolution_encoder(feature_dim=8,patch_size=4,target_num_tokens=6,fusion_mode="concat")
    x=torch.randn(2,3,12,12)
    for sizes in [[8],[8,12],[8]]:
        assert model(x,sizes).shape==(2,6,8)


@pytest.mark.parametrize("portrait", [False, True])
def test_multiscale_letterbox_preserves_pixels_and_centers_odd_padding(portrait):
    # At 8 px the short side rounds from 2.5 to 3, leaving 2 + 3 px of padding.
    images = torch.arange(1., 81.).reshape(1, 1, 5, 16).expand(1, 3, 5, 16)
    expected = [
        F.pad(F.interpolate(images, (3, 8), mode="bilinear", align_corners=False), (0, 0, 2, 3)),
        F.pad(images, (0, 0, 5, 6)),
    ]
    if portrait:
        images = images.transpose(2, 3)
        expected = [x.transpose(2, 3) for x in expected]
    backbone = SimpleViTEncoder(feature_dim=4, patch_size=2)
    seen = []
    backbone.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    model = MultiResolutionVisionEncoder(backbone, 4, 6, "average")
    assert model(images, [8, 16]).shape == (1, 6, 4)
    assert len(seen) == 2
    for actual, reference in zip(seen, expected):
        torch.testing.assert_close(actual, reference)


@pytest.mark.parametrize("portrait", [False, True])
@pytest.mark.parametrize("target", [1, 7, 16])
def test_pool_only_overlapping_patches_on_black_content(portrait, target):
    # A 2-pixel strip spans rows 3 and 4, touching two separate 2x2 patch rows.
    # Positional features expose any leakage even when all pixel values are zero.
    class SquaredPositions(nn.Module):
        def forward(self, images):
            return torch.arange(16., device=images.device).square().reshape(1, 16, 1)

    images = torch.zeros(1, 3, 8, 2) if portrait else torch.zeros(1, 3, 2, 8)
    grid = torch.arange(16.).square().reshape(1, 1, 4, 4)
    valid = grid[:, :, :, 1:3] if portrait else grid[:, :, 1:3, :]
    model = MultiResolutionVisionEncoder(SquaredPositions(), 1, target, "average")
    if target == 7:
        reference = F.adaptive_avg_pool1d(valid.flatten(2), 7)
    else:
        side = 4 if target == 16 else 1
        reference = F.adaptive_avg_pool2d(valid, (side, side)).flatten(2)
    torch.testing.assert_close(model(images, [8]), reference.transpose(1, 2))


@pytest.mark.parametrize("shape", [(1, 4096), (4096, 1)])
def test_functional_extreme_aspect_ratio_encodes_each_scale_once(shape):
    # The raw short side is smaller than the convolution kernel. Each scale must
    # preserve one content pixel and exclude every pure-padding patch from pooling.
    backbone = SimpleViTEncoder(feature_dim=4, patch_size=16)
    nn.init.constant_(backbone.patch_embed.weight, 1 / (3 * 16 * 16))
    nn.init.zeros_(backbone.patch_embed.bias)
    seen = []
    backbone.register_forward_pre_hook(lambda module, args: seen.append(args[0].shape[-2:]))
    images = torch.ones(2, 3, *shape, requires_grad=True)
    output = multi_resolution_encode(images, [224, 336], backbone, "average", 128)
    assert seen == [(224, 224), (336, 336)]
    torch.testing.assert_close(output, torch.full((2, 128, 4), 1 / 16))
    output.sum().backward()
    assert torch.isfinite(images.grad).all() and images.grad.abs().sum() > 0
