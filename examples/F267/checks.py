from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

options = ["4", "3", "5"]
first = lambda question, shown: "A"
four = lambda question, shown: "ABC"[shown.index("4")]
rows, flips, changes = audit("2 + 2?", options, 0, first)
assert [r[0] for r in rows] == ["A", "C", "B"]
assert [r[2] for r in rows] == [0, 1, 2] and flips == changes == 2
stable, flips, changes = audit("2 + 2?", options, 0, four)
assert flips == changes == 0 and all(r[-1] for r in stable)
assert audit("2 + 2?", ["5", "4", "3"], 1, first)[1:] == (2, 1)
print(rows, stable)
