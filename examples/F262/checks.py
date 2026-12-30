from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

y = [1, 0, 1, 0, 1]
scores = [0.9, 0.7, 0.7, 0.4, 0.2]
rows = sweep(y, scores)
assert rows[1] == (0.7, 2, 1, 2 / 3, 2 / 3)
assert rows[-1] == (0.2, 3, 2, 3 / 5, 1)
p, r, t = precision_recall_curve(y, scores)
np.testing.assert_allclose([a[0] for a in rows[::-1]], t)
np.testing.assert_allclose([a[3:] for a in rows[::-1]], np.c_[p[:-1], r[:-1]])
fig = draw(rows)
assert len(fig.axes[0].lines[0].get_xdata()) == len(t) + 1
# To export the curve, run fig.savefig("precision_recall.svg")
print(rows)
