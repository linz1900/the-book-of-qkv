from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

y = [0] * 99 + [1]
scores = [0.1] * 97 + [0.65, 0.75, 0.8]
base = evaluate(y, [0] * 100)
rule = evaluate(y, [int(s >= 0.6) for s in scores])
assert base == ([[99, 0], [1, 0]], 0.99, 0.0)
assert rule == ([[97, 2], [0, 1]], 0.98, 1.0)
assert evaluate([0, 0], [0, 0]) == ([[2, 0], [0, 0]], 1.0, None)
print(base, rule)
