from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

early, ns = move(True)
late, final = move(False)
torch.testing.assert_close(ns, [10.0, 2.0])
torch.testing.assert_close(final, [4.0])
assert early.norm() < 1e-6
assert late.norm() > early.norm()
torch.testing.assert_close(
    late, late.new_tensor([-0.06, -0.08]), rtol=1e-6, atol=1e-7
)
print(early, late)
