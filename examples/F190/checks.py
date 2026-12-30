from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

steps = list(stream([2, 0, 1]))
assert steps == [(2.0, 6.0), (1.0, 3.0), (1.5, 4.5)]
assert list(stream([0, 1]))[-1] == steps[1]
carry = steps[1][0]
assert list(stream([1], state=carry)) == steps[2:]
assert list(stream([], state=carry)) == []
print(steps)
