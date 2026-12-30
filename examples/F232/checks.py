from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.manual_seed(9)
a, b = nn.Linear(3, 4), nn.Linear(4, 2)
x = torch.randn(8, 3)
keep = [3, 1]
small = narrow(a, b, keep)
h = a(x).relu()
h[:, [0, 2]] = 0
ref = b(h)
assert small[0].weight.shape == (2, 3) and small[2].weight.shape == (2, 2)
assert sum(p.numel() for p in small.parameters()) == 14
torch.testing.assert_close(small(x), ref)
assert not torch.allclose(small(x), b(a(x).relu()))
print(
    "max error vs masked / original",
    (small(x) - ref).abs().max().item(),
    (small(x) - b(a(x).relu())).abs().max().item(),
)
