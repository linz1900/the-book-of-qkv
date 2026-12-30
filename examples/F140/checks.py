from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

run = trace(["It weighs 3 kg", "It weighs 3"])
assert run["scores"] == [0.5, 0.0]
assert run["after"][0] > run["before"][0] == 0.5
blind_spot = trace(["3 kg", "8 kg"])
assert blind_spot["before"] == blind_spot["after"]
print(run)
