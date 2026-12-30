from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

assert intervals(100, [12000100, 16000100, 23000100]) == (12, [4, 7])
assert intervals(10, [10]) == (0, [])
assert intervals(10, []) == (None, [])
try:
    intervals(10, [20, 19])
except ValueError:
    pass
else:
    raise AssertionError("backwards clock was accepted")
words, (first, gaps) = measure(stream)
assert words == ["blue", "green", "red"]
assert first >= 0 and len(gaps) == 2 and min(gaps) >= 0
print("Local TTFT and gaps (ms)", first, gaps)
