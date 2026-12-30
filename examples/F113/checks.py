from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

device = "cuda" if torch.cuda.is_available() else "cpu"
rows = compare(device)
print(device, rows)
assert all(t > 0 for t, m in rows.values())
assert all((m is None) == (device == "cpu") for t, m in rows.values())
