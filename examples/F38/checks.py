from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

assert inspect(True, True) == (0, 0)
assert inspect(True, False) == (0, None)
assert inspect(False, True) == (6, 3)
assert inspect(False, False) == (6, None)
