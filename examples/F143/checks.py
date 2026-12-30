from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

from collections import Counter

rows = [(q, j) for n, q in enumerate("ABCD", 1) for j in range(n)]
train, valid = holdout(rows, 1, 42)
assert {q for q, _ in train}.isdisjoint(q for q, _ in valid)
assert len({q for q, _ in valid}) == 1
assert Counter(train + valid) == Counter(rows)
assert sorted(holdout(rows[::-1], 1, 42)[1]) == sorted(valid)
print(valid, len(valid) / len(rows))
