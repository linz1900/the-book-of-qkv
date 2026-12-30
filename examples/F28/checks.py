from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

assert torch.equal(a[0], a[1]) and u[0] == u[1]
assert not torch.equal(b[0], b[1])
torch.testing.assert_close(b[0], torch.tensor([0.92, 0.84]))
torch.testing.assert_close(b[1], torch.tensor([0.84, 0.68]))
