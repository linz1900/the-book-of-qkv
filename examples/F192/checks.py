from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

x = [10.0, 0.0, 2.0, 0.0]
m = np.log(9.0)
slow = selective(x, [0.0, -m, 0.0, 0.0])
fast = selective(x, [0.0, m, 0.0, 0.0])
assert np.allclose(slow, [5.0, 4.5, 3.25, 1.625])
assert np.allclose(fast, [5.0, 0.5, 1.25, 0.625])
assert np.allclose(slow - fast, [0.0, 4.0, 2.0, 1.0])
assert np.allclose(
    selective([4.0, 7.0, 9.0], [0.0, -1000.0, 1000.0]), [2.0, 2.0, 9.0]
)
print(slow, fast)
