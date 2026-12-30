from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

r = torch.tensor([[0, 0, 4, 99], [0, 6, 99, 99]])
m = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.bool)
g = returns_to_go(r, m, 0.5)
assert g.tolist() == [[1, 2, 4, 0], [3, 6, 0, 0]]
assert torch.equal(g, returns_to_go(r.masked_fill(~m, -7), m, 0.5))
assert returns_to_go(r, m, 1)[0].tolist() == [4, 4, 4, 0]
assert returns_to_go(r, m, 0)[0].tolist() == [0, 0, 4, 0]
print(g)
