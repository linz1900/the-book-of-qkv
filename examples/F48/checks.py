from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

base, l1, l2 = penalized_steps([0.1, 2.0, -2.0, 0.0], 0.3)
torch.testing.assert_close(
    base - l1, base.new_tensor([0.02, 0.02, -0.02, 0.0])
)
torch.testing.assert_close(
    base - l2, base.new_tensor([0.002, 0.04, -0.04, 0.0])
)
assert l1[-1] == l2[-1] == base[-1] < 0
assert penalized_steps([0.01], 0.0)[1].item() < 0
print(base, l1, l2)
