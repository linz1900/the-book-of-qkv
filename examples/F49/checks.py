from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

gs = [0.0, 1.0, -1.0]
coupled = trace(False, 0.2, gs)
decay = trace(True, 0.2, gs)
plain = trace(True, 0.0, gs)
assert math.isclose(coupled[0][0], 1.9, abs_tol=1e-8)
assert math.isclose(coupled[0][1], 0.04)
assert math.isclose(coupled[0][2], 0.00016)
assert decay[0] == (1.96, 0.0, 0.0)
for a, b, c in zip(coupled, decay, plain):
    assert b[1:] == c[1:]
    assert a[1:] != b[1:] and not math.isclose(a[0], b[0])
    print(a, b)
