from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.manual_seed(33)
q, k, v = torch.randn(3, 7, 4)
p = torch.arange(7)
gap = p[:, None] - p
mask = (gap >= 0) & (gap < 3)
out, blocks = tiled(q, k, v, mask, 2)
dense = (q @ k.T / 2).masked_fill(~mask, -torch.inf).softmax(-1) @ v
torch.testing.assert_close(out, dense)
assert blocks == [(0, 0), (2, 0), (2, 2), (4, 2), (4, 4), (6, 4), (6, 6)]
assert torch.equal(out[0], v[0])
assert len(tiled(q, k, v, mask, 1)[1]) == mask.sum().item() == 18
print(blocks)
