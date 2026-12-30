from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

rows = starts(5, 3, 2, 1)
cols = starts(7, 3, 2, 1)
out = conv2d(
    torch.ones(1, 1, 5, 7), torch.ones(1, 1, 3, 3), stride=2, padding=1
)
assert cols == [-1, 1, 3, 5] == starts(8, 3, 2, 1)
assert out.shape[-2:] == (len(rows), len(cols)) == (3, 4)
assert out[0, 0, -1, -1] == 4  # four real pixels
print(rows, cols, out[0, 0])
