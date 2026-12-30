from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

tokens = torch.tensor([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
pos = torch.tensor([[0.0, 0.0], [0.5, 0.0], [0.0, -1.0]])
p = torch.tensor([2, 0, 1])
undo = p.argsort()
original = bidirectional(tokens)
moved = bidirectional(tokens[p])
assert not torch.allclose(moved, original)
torch.testing.assert_close(moved[undo], original)
anchored = bidirectional(tokens, pos)
reassigned = bidirectional(tokens[p], pos)[undo]
assert not torch.allclose(anchored, reassigned)
torch.testing.assert_close(bidirectional(tokens[p], pos[p])[undo], anchored)
print(original, moved[undo], anchored, reassigned)
