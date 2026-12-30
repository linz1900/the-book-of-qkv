from collections import defaultdict
from statistics import mean


def center(rows):
    groups, seen = defaultdict(list), set()
    for group, response_id, score in rows:
        if response_id in seen:
            raise ValueError("duplicate response ID")
        seen.add(response_id)
        groups[group].append(score)
    if any(len(xs) < 2 for xs in groups.values()):
        raise ValueError("need at least two responses per group")
    means = {key: mean(values) for key, values in groups.items()}
    offsets = {rid: score - means[key] for key, rid, score in rows}
    return means, offsets
