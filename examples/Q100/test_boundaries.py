import pytest
import torch
from solution import *

def test_euclidean_radius_on_diagonal():
    points = torch.tensor([[[1.,1.,0.],[-1.,-1.,0.]]])
    unit,_ = PointCloudEncoder.normalize_points(points)
    torch.testing.assert_close(unit.norm(dim=-1), torch.ones(1,2))


def test_padding_matches_single():
    enc = PointCloudEncoder(8)
    a = torch.randn(1,3,3,requires_grad=True)
    x = torch.cat([a,torch.full((1,2,3),torch.nan)],1)
    valid = torch.tensor([[True,True,True,False,False]])
    out = enc(x,valid)
    torch.testing.assert_close(out, enc(a))
    out.sum().backward()
    assert torch.isfinite(a.grad).all()
    with pytest.raises(ValueError):
        enc(x,torch.zeros_like(valid))


def test_coincident_points():
    x = torch.ones(2,4,3,requires_grad=True)
    y,_ = PointCloudEncoder.normalize_points(x)
    assert torch.equal(y,torch.zeros_like(y))
    y.sum().backward()
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("extent", [1e180, 1e-180])
def test_extreme_scale_preserves_direction_and_radius(extent):
    base = torch.tensor([[[1., 1., 0.], [-1., -1., 0.]]], dtype=torch.float64)
    scaled = (base * extent).requires_grad_()
    out, _ = PointCloudEncoder.normalize_points(scaled)
    torch.testing.assert_close(out, base / (2 ** .5))
    out[0, 0, 0].backward()
    assert scaled.grad.isfinite().all()


@pytest.mark.parametrize("n", [3, 5, 7])
def test_coincident_not_exact_binary(n):
    pts = torch.tensor([1., 3., 10.]).expand(1, n+1, 3).clone()
    pts[:, 0] = torch.nan
    out,_ = PointCloudEncoder.normalize_points(pts, torch.arange(n+1)[None] > 0)
    assert out.count_nonzero() == 0
