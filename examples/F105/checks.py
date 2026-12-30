from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

w = torch.tensor([2.0, 4.0, 1.0, 1.0], dtype=torch.float64)
p = top_k(w.log(), 2)
torch.testing.assert_close(p, w.new_tensor([1, 2, 0, 0]) / 3)
assert p[2:].count_nonzero() == 0 and abs(p.sum().item() - 1) < 1e-12
torch.testing.assert_close(top_k(w.log(), 4), w / w.sum())
assert top_k(
    torch.tensor([1.0, 2.0, 1.0, 1.0]), 2
).nonzero().flatten().tolist() == [0, 1]
assert top_k(torch.tensor([-2.0, -1.0]), 1).tolist() == [0.0, 1.0]
for k in (0, 5):
    try:
        top_k(w.log(), k)
    except ValueError:
        continue
    raise AssertionError(k)
print(p)
