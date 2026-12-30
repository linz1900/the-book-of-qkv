from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

for index, count in [(0, 4), (1, 9), (2, 4)]:
    image = torch.zeros(1, 1, 3, 3)
    image[0, 0, index, index] = 9
    maps = pool(image)
    corner = [a[0, 0, 0, 0].item() for a in maps]
    assert corner == ([9, 1, 2.25] if index < 2 else [0, 0, 0])
    assert maps[0].count_nonzero().item() == count
    print(index, corner)
assert pool(-torch.ones_like(image))[0].max() == -1
