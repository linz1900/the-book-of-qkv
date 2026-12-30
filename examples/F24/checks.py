from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

single = linear(x, *fuse(a, b, c, d)).flatten()
assert torch.equal(y, single)
assert y[0] + y[3] == y[1] + y[2]

xor = linear(x, a).relu().sum(dim=1)
assert xor.tolist() == [0, 1, 1, 0]
