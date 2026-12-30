from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

assert y == [-2, 3] and dx == [4, 5]
assert dw.tolist() == [[-8, 12], [-10, 15]]
out, grad, _ = probe(True)
assert out == [0, 3] and grad == [0, 5]
