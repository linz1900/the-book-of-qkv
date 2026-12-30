from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

p = torch.tensor([0.05, 0.9, 0.05])
z = p.log().requires_grad_()
q, loss = smooth(z, 1, 0.3)
torch.testing.assert_close(q, torch.tensor([0.1, 0.8, 0.1]))
assert torch.isclose(q.sum(), torch.tensor(1.0))
ref = F.cross_entropy(z, torch.tensor(1), label_smoothing=0.3)
torch.testing.assert_close(loss, ref)
(g,) = torch.autograd.grad(ref, z)
torch.testing.assert_close(g, p - q)
assert g[1] > 0
assert torch.equal(smooth(z, 0, 1)[0], smooth(z, 2, 1)[0])
print(q, g)
