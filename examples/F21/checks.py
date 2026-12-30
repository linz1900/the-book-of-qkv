from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

loss(w).backward()
assert w.grad.item() == 4 + 3
loss(w).backward()
assert w.grad.item() == 14
w.grad = None
(w.square() + 3 * w.detach()).backward()
assert w.grad.item() == 4
