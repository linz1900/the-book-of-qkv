from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

ids = torch.tensor([[2, 1], [2, 0]])
incoming = torch.tensor([[[1.0, 2.0], [5.0, 6.0]], [[3.0, -1.0], [9.0, 9.0]]])
out, grad = lookup_grad(ids, incoming)
assert out[1, 1].tolist() == [1.0, 1.0]
assert grad.tolist() == [[0.0, 0.0], [5.0, 6.0], [4.0, 1.0], [0.0, 0.0]]
_, scaled = lookup_grad(ids, incoming, True)
assert torch.equal(scaled[2], grad[2] / 2)
assert torch.equal(scaled[1], grad[1])
incoming[1, 0] = -incoming[0, 0]
assert lookup_grad(ids, incoming)[1][2].count_nonzero() == 0
print(grad, scaled)
