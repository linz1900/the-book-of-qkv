from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

x = np.linspace(-1, 1, 41)
y = x**2 + 0.2 * np.random.default_rng(7).normal(size=x.size)
tr = np.arange(0, len(x), 4)
va = np.setdiff1d(np.arange(len(x)), tr)
line, flex = [curve(x, y, tr, va, d) for d in (1, 8)]
best = flex[:, 1].argmin()
assert 0 < best < len(flex) - 1
assert flex[-1, 0] < flex[best, 0] and flex[-1, 1] > flex[best, 1]
assert np.all(line[-1] > flex[best])
assert np.allclose(line[-1], line[-20], atol=1e-5)
for t in [0, 20, 80, best, 160, 300]:
    print(t, "line", line[t], "degree 8", flex[t])
