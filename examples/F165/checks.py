from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

from random import Random

rows = [
    ("hard", "h1", 0),
    ("hard", "h2", 2),
    ("easy", "e1", 8),
    ("easy", "e2", 10),
]
means, deltas = center(rows)
assert means == {"hard": 1, "easy": 9}
assert deltas == {"h1": -1, "h2": 1, "e1": -1, "e2": 1}
assert 2 - mean(r for _, _, r in rows) < 0 < deltas["h2"]
for seed in range(6):
    Random(seed).shuffle(rows)
    assert center(rows) == (means, deltas)
print(means, deltas)
