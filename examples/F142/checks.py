from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

rows = [
    (1, "u", "A"),
    (1, "u", "A"),
    (1, "v", "tie"),
    (2, "u", "B"),
    (2, "v", "A"),
    (3, "v", "tie"),
    (4, "u", "B"),
]
kept, counts = resolve(rows)
assert kept == {1: "A", 4: "B"}
assert counts == dict(duplicates=1, ties=2, conflicts=1, all_tie=1)
assert resolve(rows + [(2, "w", "A")])[0] == kept
print(len(rows), kept, counts)
