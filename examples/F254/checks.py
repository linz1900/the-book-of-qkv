from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

for m, target in [(1, 0.75), (3, 0.5), (9, 0.25), (27, 0.1)]:
    rows, fraction = schedule(m)
    assert fraction == target
    assert all(row.count(None) == 6 for row in rows)
    for micro in range(m):
        forward = [row.index(("F", micro)) for row in rows]
        backward = [row.index(("B", micro)) for row in reversed(rows)]
        times = forward + backward
        assert all(t < u for t, u in zip(times, times[1:]))
    print(m, fraction)
assert schedule(5, 1)[1] == 0.0
for i, row in enumerate(schedule(3)[0]):
    print("stage", i, [f"{v[0]}{v[1]}" if v else "." for v in row])
