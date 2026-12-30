from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

y = torch.tensor([1.0, 1.0, 1.0, 1.0, 4.0, 4.0], dtype=torch.float64)
whole = accumulate(y, 6)
weighted = accumulate(y, 4)
naive = accumulate(y, 4, equal_batches=True)
assert naive[0] < weighted[0]
assert naive[1] > weighted[1]
torch.testing.assert_close(weighted, whole)
torch.testing.assert_close(weighted, (-2.0, 0.2))
torch.testing.assert_close(naive, (-2.5, 0.25))
torch.testing.assert_close(accumulate(y, 3, True), whole)
print(whole, weighted, naive)
