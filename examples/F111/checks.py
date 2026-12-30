from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

assert summarize(20, 45) == (45, 25)
assert summarize(32, 32) == (32, 0)
rows = measure()
if rows is not None:
    assert len(rows) == 2
    assert all(p >= d >= 0 for row in rows for p, d in row)
print(rows if rows else "CUDA unavailable")
