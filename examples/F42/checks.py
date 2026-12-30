from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

p = torch.tensor([[0.9, 0.1]], dtype=torch.float64)
q = torch.full_like(p, 0.5)
for a, b in [(p, q), (q, p)]:
    expected = (a * (a / b).log()).sum(1).mean()
    torch.testing.assert_close(kl(a, b), expected)
    torch.testing.assert_close(kl(a.repeat(2, 1), b.repeat(2, 1)), expected)
    print(kl(a, b).item())
assert kl(p, q) < kl(q, p)
assert kl(p, p).abs() < 1e-12
try:
    kl(p, p.new_tensor([[1.0, 0.0]]))
except ValueError:
    pass
else:
    raise AssertionError("zero probability accepted")
