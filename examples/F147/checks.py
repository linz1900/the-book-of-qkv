from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

from math import isclose

rows = [
    ("2+2?", "Four", "It is four"),
    ("3+2?", "Five", "It is five"),
    ("3+3?", "It is six", "The sum of three and three is exactly six"),
]
suffix = "The sky is blue."
result = audit(rows, lambda q, y: 0.1 * len(y.split()), suffix)
assert all(isclose(delta, 0.4) for _, delta, _ in result.values())
assert result["short"][2] == 2 and result["long"][2] == 0
control = audit(rows, lambda q, y: 1.0, suffix)
assert control["short"] == (2, 0.0, 0)
print(result)
