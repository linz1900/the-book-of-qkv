from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

zero = torch.zeros(2, 1)
assert kl(zero, zero).sum() == 0
assert kl(torch.ones_like(zero), zero).mean() == 0.5
weak, strong = train_vae(0.02), train_vae(4.0)
assert weak[0] > strong[0]  # compare these two specific fits
for divergence, recon, prior in (weak, strong):
    print("KL", divergence, "reconstruction", recon, "prior", prior)
