from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

print([sum(sizes(128, g)) for g in [4, 16, 32, 64]])
assert sizes(128, 32) == (64, 16)
assert sizes(5, 4) == (3, 8)
assert sum(sizes(128, 4)) * 8 / 128 == 12
assert unpack(pack([0, 15, 10]), 3) == [0, 15, 10]
assert unpack(pack([]), 0) == []
