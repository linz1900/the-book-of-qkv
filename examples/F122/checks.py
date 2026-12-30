from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.manual_seed(5)
net = torch.nn.Embedding(8, 8)
opt = torch.optim.AdamW(net.parameters(), lr=0.1)
sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1)
x = torch.tensor([[1, 2, 4, 0], [1, 5, 6, 7]])
y = torch.tensor([[-100, 2, 4, -100], [-100] * 4])
ref = cross_entropy(net(x[0, :2]), y[0, 1:3]).item()
n, loss = update(net, opt, sched, x, y)
assert n == 2 and abs(loss - ref) < 1e-6
old = net.weight.detach().clone()
clock = sched.last_epoch
blank = torch.full_like(y, -100)
blank[:, 0] = 1
assert update(net, opt, sched, x, blank) == (0, None)
assert torch.equal(net.weight, old) and sched.last_epoch == clock
assert opt.state[net.weight]["step"].item() == 1
print(n, loss)
