from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

x = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], requires_grad=True)
m = torch.stack([torch.eye(2), 4 * torch.eye(2), torch.eye(2).flip(0)])
ids = torch.tensor([[0, 1], [2, 1], [0, 2]])
w = torch.tensor([[0.25, 0.75], [0.6, 0.4], [0.2, 0.8]])
ref = torch.stack(
    [
        sum(p * (row @ m[j]) for j, p in zip(js, ps))
        for row, js, ps in zip(x, ids, w)
    ]
)
for order in (torch.arange(6), torch.tensor([4, 1, 3, 2, 0, 5])):
    y = combine(x, m, ids, w, order)
    torch.testing.assert_close(y, ref)
    assert y[0].tolist() == [3.25, 6.5]
y.sum().backward()
assert x.grad[0].tolist() == [3.25, 3.25]
print(y)
