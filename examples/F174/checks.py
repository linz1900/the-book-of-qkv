from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

from math import isclose

a = {"Q1": [1, 0, 0, 0], "Q2": [1, 1, 1, 0]}
b = {"Q1": [1, 1, 0, 0], "Q2": [0, 1, 0, 1]}
report = compare(a, b, 4, [1, 2, 4])
assert report[1] == (0.5, 0.5)
assert report[2][0] == 0.75 and isclose(report[2][1], 5 / 6)
assert report[4] == (1.0, 1.0)
assert pass_at_k({"Q": [0, 0, 0]}, 3) == 0
try:
    pass_at_k(a, 5)
except ValueError:
    pass
else:
    raise AssertionError("k exceeds the available samples")
print(report)
