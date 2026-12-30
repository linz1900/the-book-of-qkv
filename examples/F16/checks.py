from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

assert torch.equal(prediction, x + copy)
assert view.stride(0) == 0
assert view.untyped_storage().nbytes() == 12
assert copy.untyped_storage().nbytes() == 24
copy[0, 0] = 9
assert copy[1, 0] == view[0, 0] == 1
try:
    view.add_(1)
except RuntimeError:
    pass
else:
    raise AssertionError("overlapping write")
