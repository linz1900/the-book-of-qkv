from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

real = [[1.0, 2.0], [3.0, 1.0]]
pad = [900.0, -1.0]
w = torch.tensor([2.0, -1.0])
base = readout(torch.tensor([real]), torch.tensor([[True, True]]), w)
h = torch.tensor([real + [pad, pad], [pad] + real + [pad]])
mask = torch.tensor([[1, 1, 0, 0], [0, 1, 1, 0]], dtype=torch.bool)
assert base.item() == 5
assert torch.equal(readout(h, mask, w), base.expand(2))
try:
    readout(h, mask & False, w)
except ValueError:
    pass
else:
    raise AssertionError("accepted an empty row")
print(readout(h, mask, w))
