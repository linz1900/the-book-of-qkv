from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

x = [2.0, 0.0, 1.0, -1.0]
for a in (0.5, -0.5, 0.0, 1.0):
    for h in (0.0, 4.0):
        args = (x, a, 2.0, 3.0, h)
        assert np.allclose(recurrent(*args), convolution(*args))
assert np.allclose(convolution([1, 0, 0, 0], 0.5, 2, 3), [6, 3, 1.5, 0.75])
assert convolution(x, 0.5, 2, 3, 4)[0] - convolution(x, 0.5, 2, 3)[0] == 6
assert np.array_equal(convolution([0, 0, 1], 0.5, 2, 3), [0, 0, 6])
print(convolution(x, 0.5, 2, 3))
