from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

start = torch.zeros(2)
actions = torch.tensor([0, 1])
g, post = reinforce(start, actions, torch.tensor([3.0, 1.0]), 1.0)
assert g.tolist() == [-0.5, 0.5]
assert post[0] > start.softmax(0)[0] > post[1]
torch.testing.assert_close(post, torch.tensor([1.0, 0.0]).softmax(0))
_, same = reinforce(start, actions, torch.tensor([3.0, 3.0]), 1.0)
assert torch.equal(same, start.softmax(0))
print(start.softmax(0), post)
