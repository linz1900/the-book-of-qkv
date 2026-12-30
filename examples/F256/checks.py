from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

jobs = [("A", 0, 4), ("B", 0, 1), ("C", 1, 2)]
fixed, old = schedule(jobs, False)
rolling, new = schedule(jobs, True)
assert fixed == {"A": 0, "B": 0, "C": 3}
assert rolling == {"A": 0, "B": 0, "C": 0}
assert old[1] == (1, ("A",)) and new[1] == (1, ("A", "C"))
assert sum(len(batch) for _, batch in new) == 7
assert schedule(jobs, True, budget=1) == schedule(jobs, False, slots=1)
assert schedule([("D", 7, 1)], True)[1] == [(7, ("D",))]
print(fixed, old, rolling, new)
