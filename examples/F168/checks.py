from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

ratio = torch.tensor([[1.0, 99.0, 99.0], [1.0, 1.0, 1.0]], requires_grad=True)
mask = torch.tensor([[1, 0, 0], [1, 1, 1]], dtype=torch.bool)
a = torch.tensor([1.0, -1.0])
by_answer, by_token = reductions(ratio, a, mask)
assert by_answer.item() == 0 and by_token.item() == 0.5
(g,) = torch.autograd.grad(by_answer, ratio)
assert g[0].tolist() == [-0.5, 0.0, 0.0]
torch.testing.assert_close(g[1], torch.full((3,), 1 / 6))
equal_lengths = mask.clone()
equal_lengths[1, 1:] = False
x, y = reductions(ratio, a, equal_lengths)
assert x.item() == y.item() == 0
print(by_answer.item(), by_token.item(), g)
