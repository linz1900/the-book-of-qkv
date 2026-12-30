from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

p = np.array([3, 4, 11])
omega = np.array([1.0, 0.01])
a, b = phase(p, omega), phase(p, omega, 4)
assert np.allclose(a[1:] - a[0], [[1.0, 0.01], [8.0, 0.08]])
assert np.allclose(b[1:] - b[0], [[0.25, 0.0025], [2.0, 0.02]])
assert np.allclose(b, phase(p, omega / 4))


# Dot products of two equally oriented unit vectors after rotation.
def unit(t):
    return np.stack([np.cos(t), np.sin(t)], axis=-1)


assert np.allclose((unit(b) * unit(b[0])).sum(-1), np.cos(b - b[0]))
assert np.cos(2.0) < np.cos(8.0)
print(a - a[0], b - b[0])
