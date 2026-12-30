from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

assert before.tolist() == [1, 2, 6] and dx.tolist() == [1, 1, 1]
assert abs(after.sum()) < 1e-12
assert dz.abs().max() < 1e-12
assert probe(False, [1, 0, 0])[1].norm() > 0.1
_, dc = probe(False, [1, 0, 0])
assert abs(dc.sum()) < 1e-12
