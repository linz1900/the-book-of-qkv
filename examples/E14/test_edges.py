import torch
from solution import scaled_dot_product_attention as read


def test_only_the_intersection_creates_an_empty_row():
    q = torch.zeros(1, 1, 2, 16)
    k = torch.zeros(1, 1, 4, 16)
    v = torch.tensor([2., 6., 10., 14.]).view(1, 1, 4, 1).requires_grad_()
    assert read(q, k, v, is_causal=True)[0].flatten().tolist() == [2., 4.]
    visible = torch.tensor([False, True, True, True])
    y, w = read(q, k, v, visible, is_causal=True)
    assert y.flatten().tolist() == [0., 6.]
    assert w[0, 0].tolist() == [[0., 0., 0., 0.], [0., 1., 0., 0.]]
    y.sum().backward()
    assert v.grad.flatten().tolist() == [0., 1., 0., 0.]
