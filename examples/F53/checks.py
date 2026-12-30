from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

rows = warmup()
assert len(rows) == 10
for t, used, moved in rows:
    assert math.isclose(used, min(t, 5) * 0.02)
    assert math.isclose(moved, used)
    print(t, round(used, 5))
assert math.isclose(rows[4][1], rows[9][1])
