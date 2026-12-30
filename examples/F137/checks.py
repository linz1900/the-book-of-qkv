from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

weights = [-1.0, -0.09, 0.0, 0.08, 0.16, 1.0]
ids, restored, err = nearest(weights, nf4)
print(ids, restored, err, nearest(weights, uniform)[2])
assert ids.tolist() == [0, 6, 7, 8, 9, 15]
assert nearest([0.0, 0.0], nf4)[2] == 0
assert err < nearest(weights, uniform)[2]
assert nearest([6 / 7, 1.0], uniform)[2] < nearest([6 / 7, 1.0], nf4)[2]
