from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

assert not a.requires_grad and not b.requires_grad
head(a).sum().backward()
assert head.weight.grad.tolist() == [[3.0, 3.0]]
try:
    head(b)
except RuntimeError as exc:
    assert "inference" in str(exc).lower()
else:
    raise AssertionError("expected a saved-input restriction")
head.zero_grad()
head(b.clone()).sum().backward()
assert head.weight.grad.tolist() == [[3.0, 3.0]]
