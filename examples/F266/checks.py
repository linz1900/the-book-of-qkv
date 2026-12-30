from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

q = "Which city is the capital of France?"
training = [
    ("exact", "WHICH city is the capital of France!", True),
    ("near", "What city is the capital of France?", True),
    ("rewrite", "Name France's capital.", True),
    ("other", "Which city is the capital of Italy?", False),
    ("noise", "When do roses bloom?", False),
]
review, matrix = screen(q, training, 0.6)
assert matrix == {"TP": 2, "FP": 1, "FN": 1, "TN": 1}
assert [(r["id"], r["score"]) for r in review] == [
    ("exact", 1.0),
    ("near", 0.75),
    ("other", 0.75),
]
assert screen(q, training, 0.8)[1] == {"TP": 1, "FN": 2, "TN": 2}
print(review, matrix)
