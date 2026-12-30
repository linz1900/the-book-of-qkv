import re
from collections import Counter


def render(facts):
    text = " ".join(
        f"{place} has {n} {color} balls." for place, n, color in facts
    )
    return text + " How many balls are in Box?"


def reference(text):
    return sum(map(int, re.findall(r"\bBox has (\d+)", text)))


def add_all(text):
    return sum(map(int, re.findall(r"\d+", text)))


def compare(cases, predict):
    rows, counts = {}, Counter()
    for key, red, blue, extra in cases:
        facts = [("Box", red, "red"), ("Box", blue, "blue")]
        clean, changed = render(facts), render(facts + [extra])
        gold = red + blue
        if (
            extra[0] == "Box"
            or reference(clean) != gold
            or reference(changed) != gold
        ):
            raise ValueError("invalid distractor")
        if key in rows:
            raise ValueError("duplicate ID")
        a, b = predict(clean), predict(changed)
        rows[key] = (clean, changed, gold, a, b)
        counts[a == gold, b == gold] += 1
    return rows, counts
