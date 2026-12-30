from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

s = torch.zeros(2)
new, grad = update(s, 1.0)
assert grad.tolist() == [-0.5, 0.5]
assert (new[0] - new[1]).item() == 1
assert pair_loss(new) < pair_loss(s) < pair_loss(new.flip(0))
assert pair_loss(torch.tensor([-1000.0, 0.0])).item() == 1000.0
print(new, pair_loss(new), (new[0] - new[1]).sigmoid())
