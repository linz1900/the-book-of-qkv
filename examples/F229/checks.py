from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.manual_seed(8)
teacher = nn.Sequential(nn.Linear(2, 6), nn.Dropout(0.3), nn.Linear(6, 3))
base = nn.Linear(2, 3)
x, y = torch.eye(2), torch.tensor([0, 2])
before = deepcopy(teacher.state_dict())
reference = deepcopy(base)
F.cross_entropy(reference(x), y).backward()
torch.optim.SGD(reference.parameters(), lr=0.1).step()
for alpha in (0.0, 0.25, 1.0):
    student = deepcopy(base)
    print(alpha, step(student, teacher, x, y, alpha))
    assert not torch.equal(student.weight, base.weight)
    assert torch.equal(student.weight, reference.weight) == (alpha == 0)
    assert all(p.grad is None for p in teacher.parameters())
    assert all(
        torch.equal(v, before[k]) for k, v in teacher.state_dict().items()
    )
