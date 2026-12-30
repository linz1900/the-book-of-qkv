from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.manual_seed(2)
x = torch.ones(4, 8)
drop = nn.Dropout(0.5)
base, low, total = paths(x, drop.train())
print(total[0])
assert torch.equal(base, x)
assert set(low.flatten().tolist()) == {0.0, 2.0}
assert set(total.flatten().tolist()) == {1.0, 3.0}
assert torch.equal(paths(x, drop.eval())[2], 2 * x)
assert torch.equal(paths(x, nn.Dropout(1.0))[2], x)
