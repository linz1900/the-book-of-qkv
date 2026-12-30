from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

r, v = [0, 0, 4], [1, 1, 2, 0]
assert gae(r, v, 0.5, 0.0, True) == [-0.5, 0.0, 2.0]
assert gae(r, v, 0.5, 0.5, True) == [-0.375, 0.5, 2.0]
assert gae(r, v, 0.5, 1.0, True) == [0.0, 1.0, 2.0]
assert gae([0], [1, 6], 0.5, 1.0, False) == [2.0]
assert gae([0], [1, 6], 0.5, 1.0, True) == [-1.0]
print(gae(r, v, 0.5, 0.5, True))
