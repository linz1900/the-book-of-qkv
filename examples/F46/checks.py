from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

start = torch.zeros(2, dtype=torch.float64)
gs = start.new_tensor([[1, 100], [-1, 100], [1, -100]])
trace = adam_trace(start, gs)
p = torch.nn.Parameter(start.clone())
opt = torch.optim.Adam([p], lr=0.01, betas=(0.9, 0.99), eps=1e-8)
for g, (w, m, v) in zip(gs, trace):
    p.grad = g.clone()
    opt.step()
    state = opt.state[p]
    torch.testing.assert_close(w, p)
    torch.testing.assert_close(m, state["exp_avg"])
    torch.testing.assert_close(v, state["exp_avg_sq"])
    print(w, m, v)
assert abs(trace[0][0].diff().item()) < 1e-9
assert trace[1][0][0] > trace[0][0][0]
assert trace[1][0][1] < trace[0][0][1]
