from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.manual_seed(18)
model = TinyGPT(**cpu).eval()
ids = torch.tensor([encode("rain!", "|rainsow!")])
projection = model.decoder.blocks[0].attn.qkv
sizes = []
hook = projection.register_forward_pre_hook(
    lambda m, a: sizes.append(a[0].size(1))
)
cache, start = None, 0
for end in [2, 3, 4, 5]:
    ref = model(ids[:, :end])
    scores, cache = cached_step(model, ids[:, start:end], cache)
    torch.testing.assert_close(
        scores, ref[:, start:end], atol=3e-6, rtol=1e-5
    )
    assert all(k.shape == v.shape == (1, 2, end, 8) for k, v in cache)
    start = end
hook.remove()
assert sizes[::2] == [2, 3, 4, 5] and sizes[1::2] == [2, 1, 1, 1]
_, early = cached_step(model, ids[:, :2])
tail, _ = cached_step(model, ids[:, 2:], early)
torch.testing.assert_close(tail, ref[:, 2:], atol=3e-6, rtol=1e-5)
assert sum(k.numel() + v.numel() for k, v in cache) == 320
print(sum(sizes[::2]), sum(sizes[1::2]))
