from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.manual_seed(12)
q = torch.randn(32, 8)
k, v = torch.randn(129, 8), torch.randn(129, 5)
scores = (q @ k.T) / math.sqrt(8)
out, size = tiled(q, k, v)
torch.testing.assert_close(out, scores.softmax(-1) @ v)
assert size == 512 and scores.numel() == 4128
q, k = torch.ones(1, 1), torch.zeros(129, 1)
k[-1] = 5.0
out, _ = tiled(q, k, torch.ones(129, 2))
torch.testing.assert_close(out, torch.ones_like(out))
wrong = (128 + 1) / (
    128 * math.exp(-5) + 1
)  # omitted the old numerator scale
assert wrong > 60 and out.max() < 1.001
print(
    "largest tile / full score bytes",
    size * scores.element_size(),
    scores.nbytes,
)
