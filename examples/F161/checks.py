from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

r = torch.tensor([0.6, 1.0, 1.5], requires_grad=True)
positive, negative = objective(r, 1.0), objective(r, -1.0)
(gp,) = torch.autograd.grad(positive.sum(), r)
(gn,) = torch.autograd.grad(negative.sum(), r)
assert gp.tolist() == [1.0, 1.0, 0.0]
assert gn.tolist() == [0.0, -1.0, -1.0]
torch.testing.assert_close(positive, torch.tensor([0.6, 1.0, 1.2]))
torch.testing.assert_close(negative, torch.tensor([-0.8, -1.0, -1.5]))
figure = curves()
figure.canvas.draw()
print(positive, negative)
