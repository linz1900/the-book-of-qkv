from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

prefs = [[0, 1]] * 4 + [[1, 0]]
a, used, rejects, counts = dispatch(prefs, [2, 2], False)
assert a == [0, 0, None, None, 1] and used == [2, 1]
assert counts == {"first": 3, "dropped": 2}
b, used, rejects, counts = dispatch(prefs, [2, 2], True)
assert b == [0, 0, 1, 1, None] and used == [2, 2]
assert counts == {"first": 2, "fallback": 2, "dropped": 1}
assert rejects == [(2, 0), (3, 0), (4, 1), (4, 0)]
assert sum(counts.values()) == len(prefs)
print(b, rejects, counts)
