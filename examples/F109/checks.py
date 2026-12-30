from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

net = torch.nn.Linear(3, 1, bias=False, dtype=torch.float32)
adam = torch.optim.Adam(net.parameters())
assert inventory(net, adam) == (12, 0, 0, 0)
net(torch.ones(1, 3)).sum().backward()
assert inventory(net, adam)[:3] == (12, 12, 0)
adam.step()
print(inventory(net, adam))
assert inventory(net, adam)[:3] == (12, 12, 24)
adam.zero_grad(set_to_none=True)
assert inventory(net, adam)[:3] == (12, 0, 24)
