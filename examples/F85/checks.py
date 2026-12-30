from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.manual_seed(85)
ff = FeedForward(4, 12).eval()
x = torch.randn(2, 3, 4)
batch = ff(x)
flat = ff(x.reshape(6, 4)).reshape_as(x)
loop = torch.stack([torch.stack([ff(row) for row in seq]) for seq in x])
assert batch.shape == x.shape
torch.testing.assert_close(batch, flat)
torch.testing.assert_close(batch, loop)
other = x.clone()
other[0, 1] += 1.0
changed = (batch - ff(other)).abs().amax(-1) > 1e-6
assert changed.nonzero().tolist() == [[0, 1]]
print(batch.shape, changed)
