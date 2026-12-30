from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

stats = {d: sample_stats(d) for d in (4, 16, 64, 256)}
for d, (raw, scaled, over) in stats.items():
    assert math.isclose(raw, math.sqrt(d), rel_tol=0.05)
    assert 0.95 < scaled < 1.05
    assert math.isclose(over, 1 / math.sqrt(d), rel_tol=0.05)
    print(d, raw, scaled, over)
assert stats[256][0] > 7 * stats[4][0]
assert stats[256][2] < stats[4][2] / 7
