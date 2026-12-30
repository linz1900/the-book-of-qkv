import torch
import pytest
from solution import apply_rope_bidirectional, prefix_mask


def test_visibility_and_absolute_positions_are_separate():
    assert prefix_mask(4, 2).sum(-1).tolist() == [2, 2, 3, 4]
    assert prefix_mask(4, 0).equal(torch.ones(4,4,dtype=torch.bool).tril())
    assert prefix_mask(4, 4).all()
    q = torch.randn(1, 2, 4, 4)
    k = torch.randn(1, 1, 4, 4)
    ids = torch.arange(4)[None, :]
    a = apply_rope_bidirectional(q, k, 0, ids, 4)
    b = apply_rope_bidirectional(q, k, 2, ids, 4)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(a[0].norm(dim=-1), q.norm(dim=-1))
    assert a[1].shape == k.shape


def test_invalid_prefix_and_empty_input():
    q = torch.ones(1, 1, 2, 4)
    ids = torch.arange(2)[None, :]
    for p in [-1, 3]:
        with pytest.raises(ValueError):
            apply_rope_bidirectional(q, q, p, ids, 4)
    assert apply_rope_bidirectional(q[:,:,:0], q[:,:,:0], 0, ids[:,:0], 4)[0].numel()==0
