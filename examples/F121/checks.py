from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

data = [
    ("user", [10]),
    ("assistant", [20]),
    ("user", [11]),
    ("assistant", [21, 22]),
]
ids, all_y = supervised(data)
ids2, last_y = supervised(data, True)
pairs = [(i, y) for i, y in zip(ids[:-1], last_y[1:]) if y != -100]
print(pairs)
assert ids == ids2 and len(ids) == len(last_y)
assert [y for y in all_y if y != -100] == [20, 3, 21, 22, 3]
assert pairs == [(2, 21), (21, 22), (22, 3)]
assert supervised([("user", [5])])[1] == [-100] * 3
