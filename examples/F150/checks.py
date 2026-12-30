from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

import math

loss, g, prob, later = first_step(0.4, 1.0)
assert abs(loss - math.log(2)) < 1e-6
torch.testing.assert_close(g, torch.tensor([-0.2, 0.2]))
assert prob[0] > 0.5 > prob[1] and later < loss
x = torch.zeros(2, requires_grad=True)
(bug,) = torch.autograd.grad(loss_for(x, x, 0.4), x)
assert torch.equal(bug, torch.zeros_like(x))
print(loss, g, prob, later)
