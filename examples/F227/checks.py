from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

a = torch.tensor([0.70, 0.25, 0.05])
b = a[[0, 2, 1]]
hard_a, soft_a = losses(a.log(), a, 0)
hard_b, soft_b = losses(a.log(), b, 0)
assert hard_a == hard_b and soft_a < soft_b
torch.testing.assert_close(soft_b - soft_a, 0.2 * torch.tensor(5.0).log())
tie = torch.tensor([0.70, 0.15, 0.15]).log().requires_grad_()
u, v = [losses(tie, t, 0)[1] for t in (a, b)]
assert torch.isclose(u, v)
assert (
    torch.autograd.grad(u, tie)[0][1] < 0 < torch.autograd.grad(v, tie)[0][1]
)
print(float(hard_a), float(soft_a), float(soft_b))
torch.testing.assert_close(losses(a.log(), a, 1)[0], -a[1].log())
