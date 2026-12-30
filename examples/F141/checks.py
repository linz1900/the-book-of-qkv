from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

p = {7: "2 + 2?", 8: "3 + 2?"}
a = {"A": (7, "4"), "B": (7, "5"), "C": (8, "5")}
vote = pair(p, a, 7, ["A", "B"], "left")
assert vote == pair(p, a, 7, ["B", "A"], "right")
assert vote == dict(prompt="2 + 2?", chosen="4", rejected="5")
assert pair(p, a, 7, ["B", "A"], "left")["chosen"] == "5"
for order, click in [("AB", "tie"), ("AA", "left"), ("AC", "right")]:
    try:
        pair(p, a, 7, order, click)
    except ValueError:
        continue
    raise AssertionError("bad pair accepted")
print(vote)
