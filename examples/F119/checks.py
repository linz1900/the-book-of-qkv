from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

plain, y1 = encode("Log fault request timeout")
chat, y2 = encode("request timeout", "Extract fault from log")
print(list(zip(chat, y2)))
assert plain[-3:] == chat[-3:] == ["request", "timeout", "<end>"]
assert sum(y is not None for y in y1) == 5
assert sum(y is not None for y in y2) == 3
assert chat[y2.index("request") - 1] == "<assistant>"
