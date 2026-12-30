def probe(length, capacity, window=4):
    if min(length, capacity, window) < 1:
        raise ValueError("positive lengths required")
    positions = list(range(capacity))
    runs = correct = 0
    for location in range(length):
        records = [("filler", 0)] * length
        records[location] = ("code", 73)
        try:
            encoded = [(positions[i], pair) for i, pair in enumerate(records)]
        except IndexError:
            continue
        runs += 1
        answer = dict(pair for _, pair in encoded[-window:]).get("code")
        correct += answer == 73
    return runs / length, correct / runs if runs else None
