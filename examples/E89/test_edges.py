import torch
from solution import PatchEmbedding


def test_channel_order_via_interior_coordinate():
    layer = PatchEmbedding(2, 2, 1, 2)
    with torch.no_grad():
        layer.project.weight.zero_()
        layer.project.weight[0, 4] = 1
        layer.project.bias.zero_()
        layer.position.weight.zero_()
    base = torch.arange(1., 9.).view(2, 4)
    image = torch.stack((base, base + 10))[None].requires_grad_()
    y = layer(image)
    assert y.flatten().tolist() == [11, 13]
    y.sum().backward()
    expected = torch.zeros_like(image)
    expected[0, 1, 0, ::2] = 1
    assert torch.equal(image.grad, expected)
