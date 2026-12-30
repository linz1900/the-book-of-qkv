from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

q = torch.tensor([[1.0, 2.0], [1.0, 0.0]], requires_grad=True)
k = torch.tensor([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]], requires_grad=True)
v = torch.tensor([[1.0], [3.0], [99.0]], requires_grad=True)
allowed = torch.tensor([[False, False, False], [True, True, False]])
w, y = safe_attention(q, k, v, allowed)
naive = (q @ k.T).masked_fill(~allowed, -torch.inf).softmax(-1)
assert torch.isnan(naive[0]).all()
assert torch.isfinite(y).all() and y[0].item() == 0
torch.testing.assert_close(w.sum(-1), torch.tensor([0.0, 1.0]))
assert w[1, 2] == 0 and 1 < y[1].item() < 3
gq, gk, gv = torch.autograd.grad(y.sum(), (q, k, v))
assert all(torch.isfinite(g).all() for g in (gq, gk, gv))
assert gq[0].count_nonzero() == 0 and gq[1].norm() > 0
assert gk[2].norm() == gv[2].norm() == 0
_, empty = safe_attention(q, k, v, torch.zeros_like(allowed))
grads = torch.autograd.grad(empty.sum(), (q, k, v))
assert all(torch.equal(g, torch.zeros_like(g)) for g in grads)
print(w.detach(), y.detach())
with torch.autograd.detect_anomaly():
    _, new_y = safe_attention(q, k, v, allowed)
    torch.autograd.grad(new_y.sum(), (q, k, v))
