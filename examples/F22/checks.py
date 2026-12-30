from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

assert a.requires_grad and not b.requires_grad and not c.requires_grad
assert b.data_ptr() == x.data_ptr() != a.data_ptr()
a.square().sum().backward()
assert x.grad.item() == 6
b[0] = 8
assert x.item() == 8 and a.item() == c.item() == 3
leaf = c.requires_grad_()
(leaf * 2).sum().backward()
assert leaf.grad.item() == 2 and x.grad.item() == 6
