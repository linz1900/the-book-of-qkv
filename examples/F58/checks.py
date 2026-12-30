from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

import math

x = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
y = torch.arange(4)
log, pred = memorize(x, y)
assert torch.equal(pred, y) and log[-1][0] < 0.05
assert all(g > 0 and math.isclose(g, d, rel_tol=1e-4) for _, g, d in log)
stuck, _ = memorize(x, y, lr=0.0, steps=2)
assert stuck[0][1] > 0 and stuck[0][2] == 0
try:
    memorize(x[[0, 0, 2, 3]], y)
except ValueError:
    pass
else:
    raise AssertionError("contradiction missed")
print(log[0], log[-1], pred)
