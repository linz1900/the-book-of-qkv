from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

g = footprint()
mask = torch.zeros_like(g, dtype=torch.bool)
mask[2:9, 2:9] = True
assert torch.equal(g > 0, mask)
assert g.sum().item() == 81  # 9 paths with 9 inputs each
print(g.int())
