from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

ordered = epoch(False, False)
shuffled = epoch(True, False)
assert ordered[-1] == ([8, 9], [64, 81])
assert [len(ids) for ids, _ in shuffled] == [4, 4, 2]
assert sorted(i for ids, _ in shuffled for i in ids) == list(range(10))
assert epoch(True, True) == shuffled[:-1]
assert all(xs == [i * i for i in ids] for ids, xs in shuffled)
print(ordered, shuffled)
assert shuffled != ordered
