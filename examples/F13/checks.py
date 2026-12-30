from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

index = (1, 2, 1)
assert slot(x, index) == 22
assert buf[slot(x, index)] == x[index]
assert slot(x, (0, 0, 0)) == 4
try:
    slot(x, (1, 4, 0))
except IndexError:
    pass
else:
    raise AssertionError("accepted a bad column")
