from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

assert x.stride() == (12, 4, 1)
assert a.stride() == b.stride() == (12, 1, 4)
assert a.data_ptr() == x.data_ptr()
assert not a.is_contiguous()
assert torch.equal(a, b)
c = a.contiguous()
assert c.is_contiguous() and c[0, 0].tolist() == [0, 4, 8]
assert swap_rows(x[:, :1, :].contiguous())[0].is_contiguous()
