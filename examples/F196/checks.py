from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.manual_seed(37)
base = (
    nn.TransformerEncoderLayer(
        4, 2, 8, dropout=0.0, batch_first=True, norm_first=True
    )
    .double()
    .eval()
)
x, target = torch.randn(2, 2, 5, 4, dtype=torch.float64)
full, g = check(base, x, target, False)
short, t = check(base, x, target, True)
assert torch.equal(full, short)
assert not torch.allclose(g, t)
assert torch.isfinite(g).all() and t.norm() > 0
print("full and truncated gradient norms", g.norm().item(), t.norm().item())
