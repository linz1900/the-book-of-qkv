from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

adv, kl, g = tied_group(0.2, [0.75, 0.25])
assert adv.tolist() == [0.0, 0.0] and torch.isfinite(adv).all()
assert (kl > 0).all() and g[0] < 0 < g[1]
torch.testing.assert_close(g, torch.tensor([-0.05, 0.05]))
assert tied_group(0.0, [0.75, 0.25])[2].abs().sum() == 0
assert tied_group(0.2, [0.5, 0.5])[2].abs().sum() == 0
print(adv, kl, g)
