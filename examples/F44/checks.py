from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

mine, ref = parameters(), parameters()
for w, b, unused in [mine, ref]:
    loss = (3 * w + b - 2).square() / 2
    loss.backward()
    assert (w.grad.item(), b.grad.item(), unused.grad) == (3, 1, None)
sgd_step(mine, 0.1)
torch.optim.SGD(ref, lr=0.1).step()
for a, b, expected in zip(mine, ref, [0.7, -0.1, 7.0]):
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(a, a.new_tensor(expected))
assert mine[0].grad.item() == 3
print([p.item() for p in mine])
