from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

mu = torch.tensor([1.0], dtype=torch.double, requires_grad=True)
lv = torch.tensor([math.log(4.0)], dtype=torch.double, requires_grad=True)
noise = torch.tensor([0.5], dtype=torch.double)
z = rsample(mu, lv, noise)
dmu, dlv = torch.autograd.grad(z.sum(), (mu, lv))
assert abs(z.item() - 2.0) < 1e-10
assert dmu.item() == 1 and abs(dlv.item() - 0.5) < 1e-10
assert torch.autograd.gradcheck(lambda m, v: rsample(m, v, noise), (mu, lv))
print(z.item(), dmu.item(), dlv.item())
