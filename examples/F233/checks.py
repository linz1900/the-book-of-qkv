from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

x = torch.zeros(32, 32, dtype=torch.float32)
x[:, ::2] = 1.0
half = storage(x)
assert [v[0] for v in half.values()] == [4096, 10240, 6408]
assert half["COO"][1] > half["dense"][1]
x.zero_()
x[3, 7] = 1.0
one = storage(x)
assert one["dense"][0] == half["dense"][0]
assert one["COO"][0] == 20 and one["CSR"][0] == 276
assert one["COO"][1] < one["dense"][1]
print("raw / serialized bytes", half, one)
