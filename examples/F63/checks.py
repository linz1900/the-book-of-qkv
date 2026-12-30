from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

text = "北京 AI！"
tokens, chars, octets = segment(text)
assert tokens == ["北京", " ", "AI", "！"]
assert [len(tokens), len(chars), len(octets)] == [4, 6, 12]
assert "".join(tokens) == "".join(chars) == bytes(octets).decode() == text
assert len(segment("e\u0301")[1]) == 2
assert "".join(segment(" 北京  AI！\n")[0]) == " 北京  AI！\n"
print(tokens, chars, octets)
