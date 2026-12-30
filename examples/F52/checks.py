from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

for eta in [0.0, 0.02, 0.1, 0.2, 0.4, 0.5]:
    start, w, end = trial(eta)
    assert start == 10
    assert math.isclose(end, 10 * (1 - 5 * eta) ** 2, abs_tol=1e-12)
    assert (end < start) == (0 < eta < 0.4)
    print(eta, w, end)
assert trial(0.4) == (10.0, 4.0, 10.0)
