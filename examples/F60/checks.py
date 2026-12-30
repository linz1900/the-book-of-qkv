from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

scores = [0.8, 0.5, 0.7, 0.9, 0.1]
assert replay(scores, 2) == (4, 2, 4.0, 2.0)
assert replay(scores, 1) == (3, 2, 3.0, 2.0)
assert replay([0.8, 0.5, 0.5], 1) == (3, 2, 3.0, 2.0)
assert replay([0.8, 0.5, 0.6, 0.4], 2) == (4, 4, 4.0, 4.0)
print(replay(scores, 2))
