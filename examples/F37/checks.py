from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

assert ((y == 0) | (y == 4)).all()
assert abs(y.mean().item() - 3) < 0.05
assert abs(y.square().mean().item() - 12) < 0.2
assert (inv == 3).all()
assert not draw(1.0, 3)[0].any()
assert (draw(0.0, 3)[0] == 3).all()
