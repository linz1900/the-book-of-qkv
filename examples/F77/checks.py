from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

s = torch.tensor([4.0, 1.0]).log()
_, original, _ = contributions(s, torch.eye(2))
v = torch.tensor([[1.0, 0.0], [0.0, 8.0]])
terms, lengths, result = contributions(s, v)
assert original.argmax() == 0 and lengths.argmax() == 1
torch.testing.assert_close(terms, torch.tensor([[0.8, 0.0], [0.0, 1.6]]))
torch.testing.assert_close(result, s.softmax(-1) @ v)
_, norms, cancelled = contributions(
    s, torch.tensor([[1.0, 0.0], [-4.0, 0.0]])
)
assert (norms > 0).all() and torch.allclose(cancelled, torch.zeros(2))
print(terms, lengths, result)
