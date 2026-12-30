from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

from math import sqrt

r = [[1, 2, 3], [10, 20, 30]]
pop = group_advantage(r)
sample = group_advantage(r, correction=1)
expected = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64)
torch.testing.assert_close(pop[0], expected / (sqrt(2 / 3) + 1e-6))
torch.testing.assert_close(sample[0], expected / (1 + 1e-6))
assert pop[0, 2] > sample[0, 2] > 0
assert torch.allclose(pop[0], pop[1])
try:
    group_advantage([[3]], correction=1)
except ValueError:
    pass
else:
    raise AssertionError("singleton slipped through")
print(pop, sample)
