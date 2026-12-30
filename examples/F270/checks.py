from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

a = {i: {"original": int(i >= 8), "rewrite": int(i >= 8)} for i in range(100)}
b = {
    i: {"rewrite": int(i < 8 or i >= 15), "original": int(i < 8 or i >= 15)}
    for i in reversed(range(100))
}
gap, interval = paired(a, b)
assert gap == 1 and interval[0] < 0 < interval[1]
assert paired(a, a) == (0.0, None)
left = {1: {"a": 0, "b": 1}, 2: {"a": 1}}
right = {1: {"b": 1, "a": 1}, 2: {"a": 0}}
assert paired(left, right, draws=200)[0] == -25
try:
    paired(left, {1: {"a": 1}, 2: {"a": 0}})
except ValueError:
    pass
else:
    raise AssertionError("missing variant")
print("B - A in percentage points, 95% interval", gap, interval)
