def schedule(m, stages=4):
    if min(m, stages) < 1:
        raise ValueError("positive counts required")
    half = m + stages - 1
    slots = [[None] * (2 * half) for _ in range(stages)]
    for stage, row in enumerate(slots):
        for micro in range(m):
            row[micro + stage] = ("F", micro)
            row[half + stages - 1 - stage + micro] = ("B", micro)
    idle = sum(row.count(None) for row in slots)
    return slots, idle / (stages * 2 * half)
