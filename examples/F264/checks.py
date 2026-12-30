from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

cal = np.array([[4.0, 0.0]] * 4)
t = fit_temperature(cal, np.array([0, 0, 0, 1]))
assert np.isclose(t, 4 / np.log(3))
test = np.array([[3.0, 0.0], [0.0, 3.0], [4.0, 1.0]])
truth = np.array([0, 1, 1])
before, after = nll(test, truth, 1), nll(test, truth, t)
assert after < before
assert np.array_equal(test.argmax(1), probabilities(test, 1 / t).argmax(1))
assert np.isclose(fit_temperature(cal, np.zeros(4, dtype=int)), 0.1)
assert np.isclose(fit_temperature(cal, np.ones(4, dtype=int)), 100)
print("T, test NLL before and after", t, before, after)
