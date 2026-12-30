from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

x = torch.tensor(
    [[[2.0, 0.0, 1.0, 3.0], [1.0, 0.0, 2.0, 0.0], [0.0, 1.0, 3.0, 1.0]]]
)
eye = torch.eye(4)
proj = [eye, eye, eye[:, [1, 0, 3, 2]]]
out = eye + 0.25 * eye.roll(1, dims=0)
p = torch.arange(3)
lag = p[:, None] - p[None, :]
allow = (lag >= 0) & (lag <= 1)
y, a, joined = attend(x, proj, out, allow)
heads = []
for start in (0, 2):
    q, k, v = [x @ w[:, start : start + 2] for w in proj]
    heads.append(sdpa(q, k, v, attn_mask=allow, dropout_p=0.0))
ref = torch.cat(heads, -1)
torch.testing.assert_close(joined, ref)
torch.testing.assert_close(y, ref @ out)
assert joined[0, 0].tolist() == [0.0, 2.0, 3.0, 1.0]
assert not torch.allclose(a[0, 0], a[0, 1])
assert (a[:, :, 2, 0] == 0).all() and (a[:, :, 2, 1] > 0).all()
print(a, joined)
