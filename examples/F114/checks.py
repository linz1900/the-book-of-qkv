from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

y, overflow, vanished, err = roundtrip(
    [65504, 70000, 2**-24, 1e-8, 0, 1.0001]
)
print(y, err)
assert y[0] == 65504 and overflow.tolist() == [False, True] + [False] * 4
assert y[2] == 2**-24 and vanished.nonzero().flatten().tolist() == [3]
assert y[5] == 1 and err[5] > 0
