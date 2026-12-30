from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

data = prepare(RAW)
assert data["duplicates"] == {"d1": "t1"}
assert len(data["train"]) == len(data["eval"]) == 6
assert data["vocab"] == "?abc"
assert data["train"][3]["tokens"] == [1, 2, 0, 3, 1, 2, 3, 1]
for row in data["train"] + data["eval"]:
    assert "".join(data["vocab"][i] for i in row["tokens"]) == row["text"]
with TemporaryDirectory() as tmp:
    export(tmp, data)
    assert json.loads((Path(tmp) / "manifest.json").read_text()) == data
try:
    prepare(RAW + [("leak", "keep", "abcabcab")])
except ValueError as err:
    assert str(err) == "cross-split duplicate"
else:
    raise AssertionError("leaked training row")
print(data["duplicates"], data["train"][3], data["eval"][0])
