from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

turns = [("user", "Name"), ("assistant", "Ada"), ("user", "assistant")]
tokens = render(turns, True)
for i, (kind, value) in enumerate(tokens):
    print(i, kind, value)
assert tokens.count(("control", "bos")) == 1
assert tokens.count(("control", "eot")) == len(turns)
assert tokens[-1] == ("role", "assistant")
assert tokens[-3] == ("text", "assistant")
assert render(turns) == tokens[:-1]
