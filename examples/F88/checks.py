from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

initial = torch.arange(15, dtype=torch.float32).reshape(5, 3) / 15
shared = WordModel(initial, True)
split = WordModel(initial, False)
assert shared.lookup.weight is shared.head.weight
assert split.lookup.weight is not split.head.weight
assert (count(shared), count(split)) == (15, 30)
ids = torch.tensor([1, 2, 1])
targets = torch.tensor([2, 1, 3])
assert torch.equal(shared(ids), split(ids))
for model in (shared, split):
    cross_entropy(model(ids), targets).backward()
gin = split.lookup.weight.grad
gout = split.head.weight.grad
total = shared.lookup.weight.grad
assert gin[4].norm() == 0 and gout[4].norm() > 0
assert gin[1].norm() > 0 and gout[1].norm() > 0
torch.testing.assert_close(total, gin + gout)
print(gin[4], gout[4], total[4])
