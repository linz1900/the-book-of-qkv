from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

before, after, (features, eps, x0, a) = fit()
recovered = (features[:, :4] - a.sqrt() * x0) / (1 - a).sqrt()
assert torch.allclose(recovered, eps, atol=2e-6)
assert after < before
assert not torch.allclose(recovered, eps.roll(1, 0))
print(before, after)
