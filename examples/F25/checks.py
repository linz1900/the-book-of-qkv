from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

assert ds[2] == 0.25 and dt[2] == 1
assert 0 < dt[-1] < ds[-1] < 0.02
torch.testing.assert_close(ds, s * (1 - s))
torch.testing.assert_close(dt, 1 - t**2)
torch.testing.assert_close(dt, dt.flip(0))
assert chart.count("<polyline") == 4
