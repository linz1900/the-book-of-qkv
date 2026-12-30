from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

assert lo < -0.99 and hi > 0.99
bn.eval()
assert first(bn, 4.0) == first(bn, 0.0)
live = nn.BatchNorm1d(1, affine=False, track_running_stats=False)
live.eval()
assert first(live, 4.0) < 0 < first(live, 0.0)
assert bn.train()(torch.ones(1, 1, 3)).shape == (1, 1, 3)
try:
    live(torch.ones(1, 1))
except ValueError:
    pass
else:
    raise AssertionError("single observation per channel")
