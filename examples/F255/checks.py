from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

code, data = post("red blue", 2)
assert code == 200 and data["choices"][0]["text"] == "green red"
assert data["usage"] == {"prompt_tokens": 2, "completion_tokens": 2}
assert post("red   blue", 4)[0] == 200
assert post("red blue", 5) == (400, {"error": "context overflow"})
assert post("red " * 7, 1)[0] == 400
assert post("", 1)[0] == post("red", True)[0] == 400
print(data, post("red blue", 5))
