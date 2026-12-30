from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

before, g, d, direction = generator_step(2.0)
assert direction.item() < 0  # SGD subtracts this gradient
assert g.weight.item() > before[0].item()
assert d.weight.grad is None and torch.equal(d.weight, before[1])
before, g, _, direction = generator_step(0.0)
assert direction.item() == 0 and torch.equal(g.weight, before[0])
print("flat scorer gradient", direction)
