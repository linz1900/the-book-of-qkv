from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.manual_seed(17)
model = TinyGPT(**cpu).eval()
ids = torch.tensor([[1, 2, 0, 0, 0], [5, 4, 6, 7, 8]])
mask = torch.arange(5) < torch.tensor([[2], [5]])
logits = model(ids)
selected = last_valid(logits, mask)
assert selected.shape == (2, 9)
for i, size in enumerate([2, 5]):
    ref = model(ids[i : i + 1, :size])[0, -1]
    torch.testing.assert_close(selected[i], ref)
assert not torch.allclose(logits[0, -1], selected[0])
for bad in (torch.zeros_like(mask), mask.flip(1)):
    try:
        last_valid(logits, bad)
    except ValueError:
        continue
    raise AssertionError("invalid padding accepted")
print(mask.sum(1) - 1, selected.argmax(-1))
