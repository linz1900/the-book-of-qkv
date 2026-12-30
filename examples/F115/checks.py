from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

fa, fe, f = inspect(torch.float16)
ba, be, b = inspect(torch.bfloat16)
print(f, b)
assert fa == ba == 2 and be == 8 * fe
assert f[0] != f[1] and b[0] == b[1]
assert torch.isinf(f[2]) and b[2] == 70144
