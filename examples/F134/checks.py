from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.manual_seed(12)
layer = InferenceAdapter(
    torch.randn(3, 5), torch.randn(2, 5), torch.randn(3, 2), scale=0.5
)
x = torch.randn(4, 5)
y = layer(x)
assert not torch.allclose(y, x @ layer.w.T)
layer.merge()
once = layer.merged.clone()
torch.testing.assert_close(layer(x), y)
layer.merge()
assert torch.equal(once, layer.merged)
layer.unmerge()
assert torch.equal(layer(x), y)
print(y[0])
