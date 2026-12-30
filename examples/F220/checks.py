from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.manual_seed(11)
g, d = torch.nn.Linear(2, 1), torch.nn.Linear(1, 1)
opt_g = torch.optim.SGD(g.parameters(), lr=0.02)
opt_d = torch.optim.SGD(d.parameters(), lr=0.02)
before = [m.weight.detach().clone() for m in (g, d)]
trace_d, trace_g = alternate(
    g, d, opt_g, opt_d, torch.ones(4, 1), torch.ones(4, 2)
)
assert trace_d[0] and trace_d[1] > 0
assert trace_g[0] and trace_g[1] > 0
assert all(not torch.equal(m.weight, w) for m, w in zip((g, d), before))
assert d.weight.requires_grad
print(trace_d, trace_g)
