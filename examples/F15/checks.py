from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

assert not even.is_contiguous() and not left.is_contiguous()
assert shares(x, even.view(-1))
try:
    left.view(-1)
except RuntimeError:
    pass
else:
    raise AssertionError("row gap disappeared")
flat = left.reshape(-1)
assert flat.tolist() == [0, 1, 4, 5]
assert not shares(x, flat)
