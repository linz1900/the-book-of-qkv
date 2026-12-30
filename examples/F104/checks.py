from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

z = torch.tensor([4.0, 2.0, 1.0], dtype=torch.float64).log()
rows = torch.stack([temperature(z, t) for t in (0.5, 1.0, 2.0)])
assert rows.argsort(descending=True).tolist() == [[0, 1, 2]] * 3
assert rows[0, 0] > rows[1, 0] > rows[2, 0]
torch.testing.assert_close(rows[0], z.new_tensor([16, 4, 1]) / 21)
torch.testing.assert_close(rows[1], z.new_tensor([4, 2, 1]) / 7)
torch.testing.assert_close(rows[2], temperature(z + 1000, 2))
for bad in (0, -1, float("inf"), float("nan")):
    try:
        temperature(z, bad)
    except ValueError:
        continue
    raise AssertionError(bad)
print(rows)
