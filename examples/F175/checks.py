from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

args = (2, 3, 4, 4)
live, reserved = measure(*args, 8, 16)
assert live == 2 * 3 * 4 * 128 == 3072
assert reserved == 6144
assert measure(*args, 9, 16) == (live + 384, reserved)
assert measure(*args, 0, 16) == (0, reserved)
print(live, reserved)
