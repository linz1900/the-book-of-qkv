from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

samples, estimate = sample_value(4096, 0.25, 7)
assert samples[0][1] in (0, 4) and samples[0][1] != 1
assert abs(estimate - 0.25 * 4) < 0.10
assert sample_value(32, 0.0, 7)[1] == 0
assert sample_value(32, 1.0, 7)[1] == 4
print(samples[0], estimate)
