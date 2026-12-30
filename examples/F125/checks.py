from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

x = np.array([[3.0, 1.0, 1.0], [0.0, 0.0, 9.0]])
a = np.array([[2.0, -1.0, 0.0]])
b = np.array([[1.0], [2.0]])
left, right, w = compose(x, a, b)
print(left)
np.testing.assert_allclose(left, right)
assert left.tolist() == [[5.0, 10.0], [0.0, 0.0]]
assert w.shape == (2, 3) and np.linalg.matrix_rank(w) == 1
