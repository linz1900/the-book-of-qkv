from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

assert encode("slow") == [ord("s"), 257]
assert encode("ow" * 100) == list(b"ow" * 100)
for text in ["", "  slow,  北京！\n", "low\tlow", "慢🙂"]:
    ids = encode(text)
    assert decode(ids).encode() == text.encode()
    print(repr(text), ids)
