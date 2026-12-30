from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

fake = [([1, 2], t * 1_000_000) for t in range(1, 21)]
assert summary(fake, 100_000_000) == (400, 19)
requests = [(i % 32, 128 + 64 * (i % 4)) for i in range(80)]
(a, p1), old = replay(requests, 1)
(b, p4), new = replay(requests, 4)
assert old == new and len(new) == len(requests)
assert [len(x) for x in new] == [n for _, n in requests]
assert min(a, b) > 0 and min(p1, p4) >= 0
print("clients, output tokens/s, P95 ms", (1, a, p1), (4, b, p4))
print("throughput change (%)", 100 * (b / a - 1))
