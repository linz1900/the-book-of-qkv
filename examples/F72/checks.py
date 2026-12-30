from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

source = ["I", "like", "tea"]
target_inputs = ["<bos>", "我", "喜欢", "茶"]
maps = visibility(len(source), len(target_inputs))
for name, mask in maps.items():
    print(name, mask.int(), sep="\n")
assert maps["classification"][0, 2] and maps["translation source"].all()
assert maps["translation target"][1].tolist() == [True, True, False, False]
assert maps["translation cross"].shape == (4, 3)
assert maps["translation cross"][0].all()
assert maps["continuation"].sum(-1).tolist() == [1, 2, 3]
