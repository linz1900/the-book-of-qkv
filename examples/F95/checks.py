from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

ids = torch.tensor([[1, 2, 3, 4]])
# A diagnostic score table with a distinct answer in every row.
scores = 8.0 * F.one_hot(torch.tensor([[2, 3, 4, 0]]), num_classes=5)
x, y = ids[:, :-1], ids[:, 1:]
trace = [(i, x[0, : i + 1].tolist(), int(y[0, i])) for i in range(x.size(1))]
assert trace == [(0, [1], 2), (1, [1, 2], 3), (2, [1, 2, 3], 4)]
external = aligned_loss(scores[:, :-1], y)
internal = shifting_loss(scores, ids)
torch.testing.assert_close(external, internal)
assert internal.shape == (1, 3) and internal.max() < 0.002
wrong = shifting_loss(scores[:, :-1], y)
assert y[:, 1:].tolist() == [[3, 4]]
assert wrong.shape == (1, 2) and wrong.min() > 8
print(trace, internal, wrong)
