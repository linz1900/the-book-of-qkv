from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

scores = torch.tensor(
    [[2.0, 0.0], [1.0, 0.0], [0.2, 0.0], [0.1, 0.0]], requires_grad=True
)
experts, target = torch.tensor([1.0, -1.0]), torch.ones(4)
before = metrics(scores, experts, target)
(grad,) = torch.autograd.grad(before[-1], scores)
after = metrics(scores.detach() - grad, experts, target)
assert before[0].tolist() == [1.0, 0.0] and before[1] == 0
assert after[0].tolist() == [0.5, 0.5] and after[1] == 1
assert after[3] < before[3]
assert before[2] == 0 and after[2] == 2
print(before, after)
