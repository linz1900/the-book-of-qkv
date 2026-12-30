from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

batch = [pack(row, 5) for row in ([7, 8], [3, 4, 5, 6])]
assert batch[0] == ([1, 7, 8, 2, 0], [True] * 4 + [False])
assert batch[1] == ([1, 3, 4, 5, 2], [True] * 5)
assert pack([3, 4, 5], 5) == batch[1]
assert pack([7], 2) == ([BOS, EOS], [True, True])
for row, limit in [([], 1), ([BOS, 7], 4)]:
    try:
        pack(row, limit)
    except ValueError:
        continue
    raise AssertionError("invalid input accepted")
print(batch)
