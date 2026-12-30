from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

assert greedy(DRAFT, 0, 3) == [1, 3, 0]
assert verify(0, [1, 3, 0]) == [1, 2]
assert verify(0, [0, 2]) == [1]
assert verify(0, [1, 2, 3]) == [1, 2, 3, 0]
for seed in range(4):
    for n in range(13):
        assert speculative(seed, n) == greedy(TARGET, seed, n)
print(speculative(0, 9))
