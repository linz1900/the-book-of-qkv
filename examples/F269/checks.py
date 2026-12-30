from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

data = (
    [("2024-12-31", "web", 1)] * 90
    + [("2024-12-31", "manual", 1)] * 4
    + [("2025-01-01", "web", n) for n in (1, 1, 1, 0)]
    + [("2025-01-08", "manual", 0)] * 2
)
stats, worst, pooled, macro = report(data)
assert (pooled, macro) == (0.97, 0.6875)
assert worst == [("new", "manual")] and stats[worst[0]] == (2, 0)
assert stats["new", "web"] == (4, 0.75)
short, tied, _, _ = report(data[:94])
assert short["new", "web"] == (0, None) and len(tied) == 2
print(stats, worst, pooled, macro)
