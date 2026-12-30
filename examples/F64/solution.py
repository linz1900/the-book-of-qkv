from collections import Counter


def merge(symbols, pair):
    result = []
    i = 0
    while i < len(symbols):
        if tuple(symbols[i : i + 2]) == pair:
            result.append(pair[0] + pair[1])
            i += 2
        else:
            result.append(symbols[i])
            i += 1
    return result


def train(words, rounds):
    rows = [[bytes([b]) for b in w.encode()] for w in words]
    rules, history = [], []
    for _ in range(rounds):
        freq = Counter(p for row in rows for p in zip(row, row[1:]))
        if not freq:
            break
        winner = min(freq, key=lambda p: (-freq[p], p))
        rules.append(winner)
        history.append(freq)
        rows = [merge(row, winner) for row in rows]
    return rules, history, rows
