from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

alphabet = "|rainsow!"
model, _ = fit(["rain|", "snow|"], alphabet, cpu)
seen = []
hook = model.register_forward_pre_hook(
    lambda m, args: seen.append(args[0].size(1))
)
text, rows = greedy(model, alphabet, "r", 0, 7)
hook.remove()
assert text == "rain|" and len(rows) == 4
assert seen == [1, 2, 3, 4]
assert greedy(model, alphabet, "ra", 0, 2)[0] == "rain"
assert greedy(model, alphabet, "s", 0, 0) == ("s", [])
assert greedy(model, alphabet, "rain|", 0, 3) == ("rain|", [])
assert greedy(model, alphabet, "s", 0, 7)[0] == "snow|"
print(text, seen)
