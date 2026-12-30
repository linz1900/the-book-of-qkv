from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

a = torch.tensor([[1.0, -1.0, 0.0]])
b = torch.tensor([[1.0], [2.0]])
x = torch.tensor([[4.0, 2.0, 0.0]])
w = torch.ones(2, 3)
blob = save_adapter("toy", "rev-A", "q_proj", a, b, 2.0)
restored = restore(blob, w, "toy", "rev-A", "q_proj")
torch.testing.assert_close(x @ restored.T, x @ w.T + 2 * (x @ a.T) @ b.T)
assert (x @ restored.T).tolist() == [[10.0, 14.0]]
assert torch.equal(w, torch.ones_like(w))
for rev, target in [("rev-B", "q_proj"), ("rev-A", "k_proj")]:
    try:
        restore(blob, w, "toy", rev, target)
    except ValueError:
        continue
    raise AssertionError("accepted incompatible adapter")
print(x @ restored.T)
