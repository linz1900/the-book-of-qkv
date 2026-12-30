from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

x = torch.zeros(129, dtype=torch.float64)
x[-1] = 5
for size in (1, 64, 128, 129):
    p = online_softmax(x, size)
    torch.testing.assert_close(p, x.softmax(0))
    torch.testing.assert_close(online_softmax(x + 1000, size), p)
    assert abs(p.sum().item() - 1) < 1e-12
assert 0.536 < p[-1] < 0.538
wrong = (x - 5).exp() / (128 + 1)  # forgot to rescale the old denominator
assert wrong.sum() < 0.02 and not torch.allclose(p, wrong)
print("last probability / incorrect sum", p[-1].item(), wrong.sum().item())
