from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

x = np.array([[1.0, 1.0, 0.0]])
w = np.array([[10.0, 0.0, 1.0]])
a = np.eye(2, 3)
b = np.ones((1, 2))


def run(alpha):
    return output(x, w, a, b, alpha).item()


assert [run(k) for k in [0, 2, 6]] == [10, 12, 16]
assert run(6) - run(0) == 3 * (run(2) - run(0))
assert run(6) != 3 * run(2)
print(run(6))
