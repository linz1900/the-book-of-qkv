from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

a = inspect_pair(8, 6, 0.01)
b = inspect_pair(18, 16, 0.01)
assert a[:2] == b[:2] and a[2] < b[2]
assert inspect_pair(8, 6) == inspect_pair(18, 16)
assert inspect_pair(8, 10)[0] < 0.5 < a[0] < inspect_pair(16, 12)[0]
print(a, b)
