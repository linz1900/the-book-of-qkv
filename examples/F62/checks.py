from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

rows = [paired(seed) for seed in range(8)]
for row in rows:
    print(*row)
delta = np.array([r[-1] for r in rows])
assert paired(3) == rows[3]
assert all(paired(i, penalty=0.0)[-1] == 0.0 for i in range(3))
assert delta.min() < 0 < delta.max()
assert np.isclose(
    delta.mean(),
    np.mean([b for _, _, b, _ in rows]) - np.mean([a for _, a, _, _ in rows]),
)
print(
    "mean and sample SD in percentage points",
    100 * delta.mean(),
    100 * delta.std(ddof=1),
)
