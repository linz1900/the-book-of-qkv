from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

steps = [
    (0.5, 1.0, 1.0),
    (0.8, 2.0, -1.0),
    (0.5, 0.0, 2.0),
    (0.6, 1.0, 1.0),
    (0.0, 3.0, 1.0),
    (0.5, -1.0, 2.0),
    (0.2, 2.0, 3.0),
]
ref, last = reference(steps, 2.0)
for size in (1, 3, 7, 9):
    ys, end, _ = chunked(steps, size, 2.0)
    assert np.allclose(ys, ref) and np.isclose(end, last)
ys, end, ends = chunked(steps, 3, 2.0)
assert np.allclose(ends, [reference(steps[:i], 2.0)[1] for i in (3, 6, 7)])
assert np.isclose(ys[-1], 3 * last)
bad, bad_end, _ = chunked(steps, 3, 2.0, reset_at=3)
assert np.flatnonzero(~np.isclose(bad, ref)).tolist() == [3]
assert np.isclose(bad_end, last)
print(ends, ys)
