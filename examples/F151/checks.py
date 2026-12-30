from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

from math import exp, isclose

betas = [0.1, 1.0, 5.0]
runs = [trial(b) for b in betas]
for b, (loss, magnitude, p) in zip(betas, runs):
    assert isclose(magnitude, b / (1 + exp(2 * b)))
    assert isclose(p, 1 / (1 + exp(-(2 + 0.4 * magnitude))))
    assert isclose(trial(b, 0.0)[1], b / 2)
assert runs[0][0] > runs[1][0] > runs[2][0]
assert runs[1][1] > runs[0][1] > runs[2][1]
assert trial(5.0, -2.0)[1] > trial(1.0, -2.0)[1]
print(runs)
