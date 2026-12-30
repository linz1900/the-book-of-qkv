from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

gs = [2.0, -1.0, 2.0]
for damp in [0.0, 0.5]:
    p = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float64))
    opt = torch.optim.SGD([p], lr=0.1, momentum=0.8, dampening=damp)
    trace = momentum_trace(gs, damp=damp)
    assert trace[0] == (2.0, 0.8)
    for g, (v, w) in zip(gs, trace):
        p.grad = p.new_tensor(g)
        opt.step()
        assert math.isclose(opt.state[p]["momentum_buffer"].item(), v)
        assert math.isclose(p.item(), w)
    print(damp, trace)
assert momentum_trace(gs)[1][1] < 0.8
assert momentum_trace(gs, mu=0.0)[1][1] > 0.8
