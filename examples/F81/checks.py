from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

rng = torch.Generator().manual_seed(81)
target = torch.randn(2, 4, generator=rng)
source = torch.randn(3, 5, generator=rng)
m = [torch.randn(*shape, generator=rng) for shape in [(4, 2), (5, 2), (5, 4)]]
all_valid = torch.ones(3, dtype=torch.bool)
full, _ = cross(target, source, m, all_valid)
assert (full > 0).all() and torch.allclose(full.sum(-1), torch.ones(2))
valid = torch.tensor([True, True, False])
a, y = cross(target, source, m, valid)
assert a.shape == (2, 3) and y.shape == (2, 4)
assert (a[:, -1] == 0).all() and torch.allclose(a.sum(-1), torch.ones(2))
ref = sdpa(
    (target @ m[0])[None],
    (source @ m[1])[None],
    (source @ m[2])[None],
    attn_mask=valid[None, :],
)
torch.testing.assert_close(y, ref[0])
p = torch.tensor([2, 0, 1])
b, same = cross(target, source[p], m, valid[p])
torch.testing.assert_close(a[:, p], b)
torch.testing.assert_close(y, same)
print(a, y)
