from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

h = trace(7, 3, 3)
assert [sorted(row[6]) for row in h] == [
    [6],
    [4, 5, 6],
    [2, 3, 4, 5, 6],
    list(range(7)),
]
for depth, row in enumerate(h):
    for i, seen in enumerate(row):
        assert seen == set(range(max(0, i - 2 * depth), i + 1))
assert trace(7, 1, 9)[-1] == h[0]
print([sorted(row[6]) for row in h])
