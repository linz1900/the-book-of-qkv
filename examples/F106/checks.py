from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

x = torch.tensor([0.5, 0.25, 0.125, 0.125], dtype=torch.float64)
for p, n in ((0.1, 1), (0.5, 1), (0.75, 2), (0.76, 3), (1.0, 4)):
    keep, result = nucleus(x, p)
    assert keep == list(range(n))
    assert x[keep[:-1]].sum() < p <= x[keep].sum()
    torch.testing.assert_close(result.sum(), x.new_tensor(1.0))
    assert result[n:].count_nonzero() == 0
    print(p, keep, result)
torch.testing.assert_close(
    nucleus(x, 0.76)[1], x.new_tensor([4, 2, 1, 0]) / 7
)
assert nucleus(x.flip(0), 0.76)[0] == [3, 2, 0]
assert nucleus(x.new_tensor([0.5, 0, 0.5]), 1.0)[0] == [0, 2]
