from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

net = ToyQLayer().float()
x = torch.ones(1, 3, requires_grad=True)
y = net(x)
y.sum().backward()
w = net.weight() + net.B.detach() @ net.A.detach()
torch.testing.assert_close(x.grad, w.sum(0, keepdim=True))
assert set(dict(net.named_parameters())) == {"A", "B"}
assert all(p.grad.norm() > 0 for p in net.parameters())
assert net.codes.dtype == torch.uint8 and y.dtype == torch.float32
assert not any(t.requires_grad for t in net.buffers())
print(x.grad, y)
