import re
from collections import Counter


def grade(raw, gold):
    numbers = re.findall(r"[0-9]+", raw)
    return (
        numbers == [gold],
        bool(re.fullmatch(r"[0-9]+", raw)),
        raw == gold,
        len(raw),
    )


def assess(gold, before, after):
    if (
        not gold
        or gold.keys() != before.keys()
        or gold.keys() != after.keys()
    ):
        raise ValueError("unpaired outputs")
    paired = [
        (grade(before[k], g), grade(after[k], g)) for k, g in gold.items()
    ]
    differences = Counter(int(b[2]) - int(a[2]) for a, b in paired)
    return paired, differences
