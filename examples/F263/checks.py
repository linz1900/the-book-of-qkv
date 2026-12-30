from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

p = [[0.8, 0.2]] * 5 + [[0.45, 0.55], [0.55, 0.45], [0.0, 1.0]]
rows = reliability(p, [0, 0, 0, 1, 1, 1, 1, 1])
assert rows[8] == (5, 0.8, 0.6)
assert rows[7] == (0, None, None) and rows[9] == (1, 1.0, 1.0)
assert sum(n for n, _, _ in rows) == len(p)
fig = draw(rows)
assert len(fig.axes[0].collections) == 3
# To export the chart, run fig.savefig("reliability.svg")
print(rows)
