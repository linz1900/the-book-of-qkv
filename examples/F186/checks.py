from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

scores = torch.tensor(
    [[2.0, 1.0, 1.0], [-1.0, 3.0, 3.0], [1000.0, 999.0, 0.0]]
)
ids, weights = route(scores, 2)
assert ids.tolist() == [[0, 1], [1, 2], [0, 1]]
assert weights[1].tolist() == [0.5, 0.5]
p = scores.softmax(-1).gather(-1, ids)
torch.testing.assert_close(weights, p / p.sum(-1, keepdim=True))
assert torch.equal(route(scores, 1)[1], torch.ones(3, 1))
assert torch.allclose(weights.sum(-1), torch.ones(3))
print(ids, weights)
