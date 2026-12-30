from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

rules, counts, rows = train(["low", "low", "lower", "new"], 2)
assert rules == [(b"l", b"o"), (b"lo", b"w")]
assert counts[0][rules[0]] == counts[0][b"o", b"w"] == 3
assert counts[1][rules[1]] == 3 and counts[1][b"o", b"w"] == 0
assert rows[2] == [b"low", b"e", b"r"]
_, hist, rows = train(["aaa"], 1)
assert hist[0][b"a", b"a"] == 2 and rows == [[b"aa", b"a"]]
assert train(["a", "b"], 2)[0] == []
print(rules, counts)
