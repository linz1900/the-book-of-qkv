from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

cases = [
    ("a", 3, 2, ("Shelf", 7, "red")),
    ("b", 1, 4, ("Bag", 0, "blue")),
    ("c", 6, 2, ("Shelf", 3, "red")),
]
rows, transitions = compare(cases, add_all)
assert rows["a"][2:] == (5, 5, 12)
assert transitions == {(True, False): 2, (True, True): 1}
assert compare(cases, reference)[1] == {(True, True): 3}
try:
    compare([("x", 2, 1, ("Box", 1, "green"))], add_all)
except ValueError:
    pass
else:
    raise AssertionError("changed ground truth")
print(rows["a"], transitions)
