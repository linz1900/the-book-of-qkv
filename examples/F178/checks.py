from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.manual_seed(18)
x, down = torch.randn(5, 8), torch.randn(8, 3)
uk, uv = torch.randn(2, 2, 3, 2)
a, b, sizes = compare(x, down, uk, uv, torch.randn(2, 2))
assert a.shape == b.shape == (2, 2)
torch.testing.assert_close(a, b)
assert sizes == (160, 60)
_, uniform, _ = compare(x, down, uk, uv, torch.zeros(2, 2))
torch.testing.assert_close(uniform, ((x @ down) @ uv).mean(1))
print(sizes)
