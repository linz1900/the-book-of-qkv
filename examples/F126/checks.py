from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.manual_seed(1)
layer = LowRankLinear(nn.Linear(5, 3).double(), rank=2, alpha=6)
x = torch.randn(2, 4, 5, dtype=torch.float64)
assert torch.equal(layer(x), layer.base(x))
with torch.no_grad():
    layer.B.normal_()
weight = layer.base.weight + 3 * (layer.B @ layer.A)
torch.testing.assert_close(layer(x), F.linear(x, weight, layer.base.bias))
assert layer(x).shape == (2, 4, 3)
assert not layer.base.weight.requires_grad
print(layer(x)[0, 0])
