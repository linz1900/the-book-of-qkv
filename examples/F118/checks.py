from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

before, after = adapt([1, 9])
_, replay = adapt([4, 6])
print(before, after, replay)
assert after[0] > before[0] and after[1] < before[1]
assert replay[0] < after[0]
assert adapt([1, 9], steps=0)[1] == before
