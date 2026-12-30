from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

s = torch.tensor([[2.0, 0.0, -1.0], [1.0, 1.0, 0.0]])
t = torch.tensor([[3.0, 1.0, -3.0], [1.0, 0.0, 4.0]])
for T in (1.0, 2.0, 4.0):
    raw = distill_grad(s, t, T, False)
    fixed = distill_grad(s, t, T, True)
    exact = ((s / T).softmax(-1) - (t / T).softmax(-1)) / (T * len(s))
    torch.testing.assert_close(raw, exact)
    torch.testing.assert_close(fixed, raw * T**2)
    print(T, raw.norm().item(), fixed.norm().item())
assert not torch.allclose(
    distill_grad(s, t, 1, True), distill_grad(s, t, 2, True)
)
assert distill_grad(s, s, 2, True).abs().max() < 1e-6
