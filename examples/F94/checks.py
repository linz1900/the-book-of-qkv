from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

docs = [list(range(8)), [20, 21, 22], [30, 31, 32, 33]]
ds = Windows(docs, 3)
assert ds.starts == [(0, 0), (0, 3), (2, 0)]
assert [z.tolist() for z in ds[0]] == [[0, 1, 2], [1, 2, 3]]
assert [z.tolist() for z in ds[-1]] == [[30, 31, 32], [31, 32, 33]]
batches = list(DataLoader(ds, batch_size=2, shuffle=False, drop_last=False))
assert [x.shape[0] for x, y in batches] == [2, 1]
pairs = [
    (a, b)
    for x, y in batches
    for a, b in zip(x.flatten().tolist(), y.flatten().tolist())
]
assert pairs == [(n, n + 1) for n in [0, 1, 2, 3, 4, 5, 30, 31, 32]]
assert len(Windows([[1, 2], [3, 4]], 3)) == 0
print(pairs)
