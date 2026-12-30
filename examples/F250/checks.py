from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

padded = assignments(5, False)
dropped = assignments(5, True)
assert padded == [[0, 2, 4], [1, 3, 0]]
assert dropped == [[0, 2], [1, 3]]
assert assignments(4, True) == assignments(4, False)
assert assignments(1, True) == [[], []]
for epoch in range(3):
    a, b = assignments(5, False, shuffle=True, epoch=epoch)
    assert len(a) == len(b) == 3 and set(a + b) == set(range(5))
    assert a[0] == b[-1]
print("padded / dropped", padded, dropped)
