from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

first, second = first_steps()
print(first, second)
assert first[0] == 3 and first[1] == 0 and first[2] > 0
assert second[1] > 0
assert first_steps(True) == [(3, 0, 0), (3, 0, 0)]
