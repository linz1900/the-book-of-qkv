from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.manual_seed(4)
x, w, b = torch.randn(2, 7, 3), torch.randn(5, 3), torch.arange(5.0)
parts = output_shards(x, w, b)
assert [p.shape[-1] for p in parts] == [3, 2]
ref = F.linear(x, w, b)
torch.testing.assert_close(torch.cat(parts, dim=-1), ref)
assert not torch.allclose(torch.cat(parts[::-1], dim=-1), ref)
w2, b2 = torch.randn(4, 5), torch.ones(4)
torch.testing.assert_close(next_layer(parts, w2, b2), F.linear(ref, w2, b2))
print([p.shape for p in parts])
