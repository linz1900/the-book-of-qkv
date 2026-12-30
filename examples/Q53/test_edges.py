import torch
from solution import Projector


def test_patch_independence_beyond_permutation():
    layer = Projector(1, 1, 2, "gated")
    with torch.no_grad():
        layer.linear.weight.fill_(1)
        layer.linear.bias.zero_()
        layer.gate.weight.zero_()
        layer.gate.bias.zero_()
    x = torch.tensor([[2.], [6.]], requires_grad=True)
    y = layer(x)
    assert y.tolist() == [[1.], [3.]]
    assert layer(torch.tensor([[4.], [6.]]))[1].item() == 3
    y[1].backward()
    assert x.grad.tolist() == [[0.], [.5]]

    projector = Projector(3, 4, 7)
    rows = torch.arange(30.).reshape(2, 5, 3) / 30
    edited = rows.clone()
    edited[0, 0] += 1
    for mode in ("linear", "mlp", "gated"):
        projector.set_mode(mode)
        ref = torch.cat([projector(r[None]) for r in rows.flatten(0, 1)])
        y = projector(rows)
        torch.testing.assert_close(y, ref.view(2, 5, 4))
        torch.testing.assert_close(y.flatten(0, 1)[1:], projector(edited).flatten(0, 1)[1:])
