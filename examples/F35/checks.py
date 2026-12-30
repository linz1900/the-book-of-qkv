from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.testing.assert_close(ln(x), ln(x + 10))
assert not torch.allclose(rn(x), rn(x + 10))
torch.testing.assert_close(rms(x), rn(x))
torch.testing.assert_close(ln(x - 2), rn(x - 2))
assert not rn(torch.zeros_like(x)).any()
same = torch.full_like(x, 3.0)
assert not ln(same).any() and rn(same).min() > 0.99
