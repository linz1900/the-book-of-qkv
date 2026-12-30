from string import ascii_uppercase


def audit(question, options, gold_id, choose):
    n = len(options)
    if not 2 <= n <= 26 or gold_id not in range(n):
        raise ValueError("invalid item")
    letters = ascii_uppercase[:n]
    rows = []
    for shift in range(n):
        order = [(j + shift) % n for j in range(n)]
        display = [options[j] for j in order]
        target = letters[order.index(gold_id)]
        reply = choose(question, display)
        if reply not in list(letters):
            raise ValueError("invalid answer")
        selected = order[letters.index(reply)]
        rows.append((target, reply, selected, selected == gold_id))
    flips = sum(r[2] != rows[0][2] for r in rows[1:])
    changes = sum(r[3] != rows[0][3] for r in rows[1:])
    return rows, flips, changes
