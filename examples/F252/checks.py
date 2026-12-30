from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

released, n1 = residency(True)
kept, n2 = residency(False)
assert [n for _, n in released] == [10, 18, 10, 22, 10, 22, 10, 18, 10]
assert [n for _, n in kept] == [10, 18, 30, 30, 18, 18, 10]
assert (n1, n2) == (4, 2)
assert residency(False, (8,))[1] == 1
for name, events in [("reshard", released), ("keep", kept)]:
    print(name, events)
