import torch
from torch import nn
from solution import PointCloudEncoder


def test_sampling_multiplicity_changes_centroid_before_pooling():
    model = PointCloudEncoder(1)
    model.mlp = nn.Linear(3, 1, bias=False)
    model.global_proj = nn.Identity()
    with torch.no_grad():
        model.mlp.weight.copy_(torch.tensor([[1., 0., 0.]]))
    x = torch.tensor([[[0., 0., 0.], [2., 0., 0.], [2., 0., 0.]]])
    valid = torch.tensor([[True, True, False]])
    order = [2, 0, 1]
    assert model(x).item() == .5
    assert model(x, valid).item() == 1.
    y, m = x[:, order], valid[:, order]
    u, _ = model.normalize_points(x, valid)
    v, _ = model.normalize_points(y, m)
    torch.testing.assert_close(model.mlp(v), model.mlp(u)[:, order])
    shifted = y * 3 + torch.tensor([5., 0., 0.])
    torch.testing.assert_close(model(shifted, m), model(x, valid))


def test_huge_common_x_preserves_orthogonal_separation():
    x = torch.tensor([[[1e180, 0., 0.], [1e180, 2., 0.]]], dtype=torch.double)
    y, _ = PointCloudEncoder.normalize_points(x)
    assert y[:, :, 1].tolist() == [[-1., 1.]]
