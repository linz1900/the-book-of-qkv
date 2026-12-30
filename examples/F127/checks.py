from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

for r, n in [(1, 12), (2, 24), (4, 48)]:
    assert count([(8, 4, r)]) == (n, n)
assert count([(8, 4, 2), (8, 2, 3)]) == (54, 54)
assert count([]) == (0, 0)
print(count([(8, 4, 4)]))
