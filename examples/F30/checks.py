from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

assert down == [1 / 16, 1 / 8, 1 / 4, 1 / 2, 1]
assert up == [16, 8, 4, 2, 1]
assert gradient_trace([1.0, 0.0, 1.0]) == [0, 0, 1, 1]
