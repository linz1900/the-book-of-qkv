from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

allow = torch.tensor([True, True, False])
pre, post, fixed = compare(torch.tensor([2.0, 3.0, 5.0]).log(), allow)
torch.testing.assert_close(pre, torch.tensor([0.4, 0.6, 0.0]))
torch.testing.assert_close(post, torch.tensor([0.2, 0.3, 0.0]))
torch.testing.assert_close(fixed, pre)
ones = torch.ones(3)
assert torch.isclose(post @ ones, torch.tensor(0.5))
assert torch.isclose(pre @ ones, torch.tensor(1.0))
extreme = torch.tensor([0.0, 0.0, 1000.0])
safe, lost, repair = compare(extreme, allow)
assert safe.tolist() == [0.5, 0.5, 0.0] and lost.sum() == 0
assert repair is None
print(pre, post, fixed)
