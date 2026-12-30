from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

from math import exp, isclose

v, g, p, after, g2 = one_group([2.0, 0.0])
assert v == 0.0 and g.tolist() == [-0.5, 0.5]
assert isclose(p[0].item(), 1 / (1 + exp(-1)))
assert isclose(after, 0.2) and g2.abs().sum() == 0
_, reverse, q, _, _ = one_group([0.0, 2.0])
assert torch.equal(reverse, -g) and torch.allclose(q, p.flip(0))
print(v, g, p, after, g2)
