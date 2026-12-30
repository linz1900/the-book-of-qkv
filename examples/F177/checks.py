from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.manual_seed(17)
q = torch.randn(4, 3)
for g, mapping in [(1, [0] * 4), (2, [0, 0, 1, 1]), (4, [0, 1, 2, 3])]:
    k, v = torch.randn(2, g, 5, 3)
    assert torch.arange(g).repeat_interleave(4 // g).tolist() == mapping
    kk, vv = (a.repeat_interleave(4 // g, dim=0) for a in (k, v))
    ref = torch.nn.functional.scaled_dot_product_attention(q[:, None], kk, vv)
    assert grouped(q, k, v).shape == q.shape
    torch.testing.assert_close(grouped(q, k, v), ref[:, 0])
    print(g, mapping)
try:
    grouped(q, k[:3], v[:3])
except ValueError:
    pass
else:
    raise AssertionError("uneven groups accepted")
