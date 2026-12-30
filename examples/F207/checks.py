from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

h = torch.tensor(
    [[1.0, 0.0, 8.0], [1.0, 0.0, 0.0], [0.0, 1.0, 8.0], [0.0, 1.0, 0.0]],
    requires_grad=True,
)
z, (before, after) = snapshot(h)
assert neighbors(before)[0].item() == 2
assert neighbors(after)[0].item() == 1
assert not before.requires_grad and z.requires_grad
z.sum().backward()
assert h.grad[:, 2].count_nonzero() == 0
print(neighbors(before), neighbors(after))
h0 = torch.tensor([[-2.0, 1.0, 3.0]])
assert snapshot(h0)[0].tolist() == [[0.0, 1.0]]
