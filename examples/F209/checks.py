from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.manual_seed(11)
train = torch.randn(128, 2) * torch.tensor([1.0, 2.0])
test = torch.randn(128, 2) * torch.tensor([1.0, 2.0])
start = nn.Linear(2, 1, bias=False)
trained = deepcopy(start)
pretrain(trained, train)
scores = []
for encoder in (start, trained):
    accuracy, old = probe(encoder, train, test)
    assert torch.equal(encoder.weight, old)
    assert 0 <= accuracy <= 1
    scores.append(accuracy.item())
    print(encoder.weight.detach(), accuracy.item())
assert scores[1] > scores[0]  # this seed and task only
assert trained.weight[0, 1].abs() < 0.01
