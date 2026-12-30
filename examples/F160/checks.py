from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

actions = torch.tensor([[0, 1, -100]])
keep = torch.tensor([[True, True, False]])
old = torch.tensor([[0.2, 0.3, 0.0]]).log()
before = torch.tensor([[[0.2, 0.8], [0.7, 0.3], [0.5, 0.5]]]).log()
after = torch.tensor([[[0.3, 0.7], [0.8, 0.2], [0.5, 0.5]]]).log()
initial = ratios(before, old, actions, keep)
r = ratios(after, old, actions, keep)
torch.testing.assert_close(initial, torch.ones(2))
torch.testing.assert_close(r, torch.tensor([1.5, 2 / 3]))
assert len(r) == 2 and torch.isfinite(r).all()
assert abs(r.prod().item() - 1) < 1e-6
try:
    ratios(after, old, actions, keep & False)
except ValueError:
    pass
else:
    raise AssertionError("empty batch accepted")
print(initial, r)
