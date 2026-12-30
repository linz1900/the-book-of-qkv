from collections import defaultdict
from statistics import mean


def audit(rows, score, suffix):
    changes = defaultdict(list)
    for q, answer, rival in rows:
        bucket = "short" if len(answer.split()) <= 2 else "long"
        base, other = score(q, answer), score(q, rival)
        extended = score(q, answer + " " + suffix)
        changes[bucket].append((extended - base, base < other < extended))
    return {
        k: (len(v), mean(d for d, _ in v), sum(f for _, f in v))
        for k, v in changes.items()
    }
