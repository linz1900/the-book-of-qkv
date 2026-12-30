import math
import torch
from solution import QueryReader


def test_equal_queries_disambiguate_weight_axis():
    m = QueryReader(2, 1, 2)
    with torch.no_grad():
        m.query.fill_(1)
        m.key.weight.copy_(torch.tensor([[1., 0.]]))
        m.value.weight.copy_(torch.tensor([[0., 1.]]))
    mask = torch.ones(1, 3, dtype=torch.bool)
    for first, expected in ((0., 3.), (6., 4.)):
        x = torch.tensor([[[0., first], [math.log(2), 0.], [math.log(3), 6.]]])
        y, weights = m(x, mask)
        torch.testing.assert_close(weights, torch.tensor([[[1/6, 2/6, 3/6]] * 2]))
        torch.testing.assert_close(y, torch.full_like(y, expected))


def test_reject_wrong_device_before_reading_mask():
    import pytest
    patches = torch.ones(1, 2, 2)
    mask = torch.empty(1, 2, dtype=torch.bool, device="meta")
    with pytest.raises(ValueError, match="device"):
        QueryReader(2, 1, 2)(patches, mask)
