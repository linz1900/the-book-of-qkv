from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

assert lifetime("cpu") == (None,) * 4
if torch.cuda.is_available():
    rows = lifetime("cuda")
    print(rows)
    assert rows[1][0] >= rows[0][0] + 2**22
    assert rows[2][0] < rows[1][0]
