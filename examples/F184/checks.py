from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

lengths = [3, 6, 9, 12]


def ends(doc, key):
    return dict(doc[:2] + doc[-2:]).get(key)


rates = evaluate(ends, lengths)
assert np.allclose(
    rates, [[1, 1, 1], [1, 0, 1], [2 / 3, 0, 2 / 3], [0.5, 0, 0.5]]
)
assert evaluate(lambda doc, k: dict(doc)[k], lengths).min() == 1
fig = heatmap(rates, lengths)
assert np.array_equal(fig.axes[0].images[0].get_array(), rates)
print(rates)
# In a notebook, display(fig). In a script, use fig.savefig("hits.png").
