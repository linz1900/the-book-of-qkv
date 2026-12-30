from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

betas = torch.linspace(0.01, 0.25, 64)
abar = torch.cat([torch.ones(1), (1 - betas).cumprod(0)])
x = torch.tensor([[0.8, -0.9, 1.0, -0.7]])
for t in (1, 2):
    left = reverse(x, t, abar, torch.zeros_like(x), stripe_epsilon)
    right = reverse(x, t, abar, torch.ones_like(x), stripe_epsilon)
    assert torch.equal(left, right) == (t == 1)
images = sample(abar, 11, stripe_epsilon)
assert torch.isfinite(images).all()
assert torch.allclose(images[:, :, 0], -images[:, :, 1], atol=1e-5)
print(images)
x = torch.zeros(1, 4)
a = abar[2]
b = abar[1]
sd = ((1 - a / b) * (1 - b) / (1 - a)).sqrt()
z = reverse(x, 2, abar, torch.ones_like(x), stripe_epsilon)
torch.testing.assert_close(z, sd * torch.ones_like(x))
