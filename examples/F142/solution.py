from collections import Counter, defaultdict


def resolve(rows):
    # pair_id identifies a prompt and its two canonical answers A, B
    seen, votes, counts = set(), defaultdict(set), Counter()
    for pair_id, voter, pick in rows:
        if pick not in ("A", "B", "tie"):
            raise ValueError("unknown ballot")
        key = pair_id, voter
        if key in seen:
            counts["duplicates"] += 1
            continue
        seen.add(key)
        choices = votes[pair_id]
        if pick == "tie":
            counts["ties"] += 1
        else:
            choices.add(pick)
    kept = {}
    for key, choices in votes.items():
        if len(choices) == 1:
            kept[key] = next(iter(choices))
        else:
            counts["conflicts" if choices else "all_tie"] += 1
    return kept, counts
