from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

import math

w = torch.tensor([1.0, 3.0])
for n in [0, 3, 20]:
    z = torch.tensor(
        [[0.0, 0.0], [math.log(3), 0.0]] + [[9.0, -5.0]] * n,
        requires_grad=True,
    )
    y = torch.tensor([0, 1] + [-100] * n)
    for weights, k in [(None, 1), (w, 3), (10 * w, 3)]:
        loss = token_mean(z, y, weights)
        expected = (math.log(2) + k * math.log(4)) / (1 + k)
        assert math.isclose(loss.item(), expected, rel_tol=1e-6)
        torch.testing.assert_close(
            loss, F.cross_entropy(z, y, weight=weights)
        )
        (grad,) = torch.autograd.grad(loss, z)
        assert grad[2:].count_nonzero() == 0
        print(n, k, loss.item())
assert token_mean(z, y.fill_(-100), w) is None
assert token_mean(z, y.fill_(0), torch.zeros_like(w)) is None
