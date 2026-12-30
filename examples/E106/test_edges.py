import torch
from solution import AudioAligner


def test_divisible_boundary_and_interior_padding():
    model = AudioAligner(1, 1, 2)
    with torch.no_grad():
        model.proj.weight.fill_(1)
    for pad in ([], [float("nan")]):
        values = [0., 0.] + pad + [6., 0., 0., 0.]
        x = torch.tensor(values).reshape(1, -1, 1).requires_grad_()
        valid = x.detach().isfinite().squeeze(-1)
        y, n = model(x, valid)
        assert y.flatten().tolist() == [2, 0] and n.tolist() == [[3, 3]]
        y[0, 0].backward()
        expected = [1/3, 1/3] + [0.] * len(pad) + [1/3, 0., 0., 0.]
        torch.testing.assert_close(x.grad.flatten(), torch.tensor(expected))
