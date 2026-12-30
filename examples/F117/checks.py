from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

ref = derivative(1, half_path=False)
rescued = derivative(4096)
print(ref, derivative(1), rescued)
assert ref > 0 and derivative(1) == 0
assert abs(rescued / ref - 1) < 0.002
assert derivative(4096, lose_coefficient=True) == 0
