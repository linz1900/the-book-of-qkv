from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

cdf = (1 + torch.erf(x / 2**0.5)) / 2
torch.testing.assert_close(g, x * cdf)
torch.testing.assert_close(ds, torch.sigmoid(x) + s * (1 - x.sigmoid()))
torch.testing.assert_close(s, x * torch.sigmoid(x))
assert g[3] < 0 and s[3] < 0
assert dg[0] < 0 and ds[0] < 0
assert dg[4] == ds[4] == 0.5
pdf = torch.exp(-0.5 * x.square()) / (2 * torch.pi) ** 0.5
torch.testing.assert_close(dg, cdf + x * pdf)
