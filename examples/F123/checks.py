from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

gold = {"case1": "17", "case2": "8", "case3": "42"}
base = {"case1": "ID 17", "case2": "8", "case3": "42"}
tuned = {"case1": "17", "case2": "9", "case3": "42"}
rows, counts = assess(gold, base, tuned)
print(rows, counts)
assert counts == {-1: 1, 0: 1, 1: 1}
assert rows[0][0][:3] == (True, False, False)
assert sum(b[0] for a, b in rows) == 2
assert not grade("17 or 19", "17")[0]
