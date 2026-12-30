from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

states = torch.eye(2)
policy = nn.Linear(2, 2)
critic = nn.Linear(2, 1, bias=False)
with torch.no_grad():
    critic.weight.copy_(torch.tensor([[1.0, 2.0]]))
before = [p.detach().clone() for p in policy.parameters()]
old = critic(states).squeeze(-1).detach()
target, start, end = train_critic(
    critic, states, old, torch.tensor([2.0, -1.0])
)
assert target.tolist() == [3.0, 1.0] and not target.requires_grad
assert start == 2.5 and end == 0.625
assert all(torch.equal(x, y) for x, y in zip(before, policy.parameters()))
assert all(p.grad is None for p in policy.parameters())
print(target, start, end)
