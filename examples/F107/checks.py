from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

weights = torch.tensor([0.5, 0.25, 0.125, 0.125])
rng = torch.Generator(device="cpu").manual_seed(107)
initial = rng.get_state().clone()
prefix = draws(weights, rng, 5)
saved = checkpoint(rng)
assert not torch.equal(initial, restore(saved).get_state())
continuation = draws(weights, rng, 12)
_ = torch.rand(100)  # unrelated global generator
other = restore(saved)
assert draws(weights, other, 12) == continuation
assert torch.equal(rng.get_state(), other.get_state())
restarted = torch.Generator().manual_seed(107)
assert draws(weights, restarted, 5) == prefix
assert torch.equal(restarted.get_state(), restore(saved).get_state())
print(prefix, continuation)
