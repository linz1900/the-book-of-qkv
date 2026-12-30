from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.testing.assert_close(per_token(x), by_token(x))
assert torch.equal(by_token(x)[0, 0], by_token(y)[0, 0])
assert not torch.equal(joint(x)[0, 0], joint(y)[0, 0])
assert torch.equal(joint(x)[1], joint(y)[1])
assert not per_token(torch.ones_like(x)).any()
