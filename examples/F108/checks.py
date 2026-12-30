from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

text = "A雨后\U0001f324B"
data = text.encode("utf-8")
pieces = list(decode_stream(bytes([b]) for b in data))
assert pieces == list(text)
for i in range(len(data) + 1):
    chunks = (data[:i], b"", data[i:])
    assert "".join(decode_stream(chunks)) == data.decode("utf-8")
rain = "雨".encode("utf-8")
decoder = codecs.getincrementaldecoder("utf-8")()
assert [decoder.decode(bytes([b])) for b in rain] == ["", "", "雨"]
truncated = rain[:2]
assert list(decode_stream([truncated], errors="replace")) == ["\ufffd"]
try:
    list(decode_stream([truncated]))
except UnicodeDecodeError:
    pass
else:
    raise AssertionError("missing final flush")
decoder = codecs.getincrementaldecoder("utf-8")()
assert decoder.decode(rain[:1]) == ""
try:
    decoder.decode(b"A", final=False)
except UnicodeDecodeError:
    pass
else:
    raise AssertionError("invalid continuation byte")
print(pieces)
