import torch
from solution import MultiHeadAttention


def test_head_swap_is_invisible_in_mean():
    layer = MultiHeadAttention(2, 2, bias=False, batch_first=True)
    with torch.no_grad():
        for proj in (layer.v_proj, layer.out_proj):
            proj.weight.copy_(torch.eye(2))
    q = torch.zeros(1, 1, 2)
    k = torch.zeros(1, 2, 2)
    v = torch.tensor([[[2., 20.], [6., 60.]]])
    mask = torch.tensor([[[False, True]], [[True, False]]])
    a, wa = layer(q, k, v, mask)
    b, wb = layer(q, k, v, mask.flip(0))
    assert wa.tolist() == wb.tolist() == [[[.5, .5]]]
    assert a.tolist() == [[[2., 60.]]] and b.tolist() == [[[6., 20.]]]
    c, _ = layer(q, k, v, mask, torch.tensor([[False, True]]))
    assert c.tolist() == [[[2., 0.]]]
    _, w = layer(q, k, v, torch.tensor([[0., 1.]]))
    torch.testing.assert_close(w, torch.tensor([[[.26894143, .7310586]]]))


def test_single_head_half_product():
    layer = MultiHeadAttention(1, 1, bias=False, batch_first=True).half().eval()
    with torch.no_grad():
        for p in layer.parameters():
            p.fill_(1)
    x = torch.full((1, 1, 1), 300., dtype=torch.float16)
    y, p = layer(x, x, x)
    assert y.item() == 300 and p.item() == 1
