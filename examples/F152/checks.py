from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

gold = {"1+1": "2", "2+2": "4", "3+3": "6"}


def judge(prompt, left, right):
    a, b = left == gold[prompt], right == gold[prompt]
    return None if a == b else (0 if a else 1)


held_out = [("1+1", "3", "2"), ("2+2", "4", "4"), ("3+3", "6", "5")]
report = evaluate(held_out, judge, 13)
assert report == ({"win": 1, "tie": 1, "loss": 1}, 1 / 3, 1 / 2)
assert evaluate(held_out, judge, 13, swap=True) == report
assert evaluate(held_out[1:2], judge, 13)[2] is None
print(report)
