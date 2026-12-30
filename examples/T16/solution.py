"""Tiny prefix search and a character-level recognizer. Python 3.10+.

The search score is raw log probability. No length reward or constrained
renormalization. Every path ends with an explicit end token.
"""
from math import exp, isclose, isfinite, log

END = "<eos>"


def tree(first=.6):
    if not isfinite(first) or not 0 < first < 1:
        raise ValueError("first probability must be in (0,1)")
    return {
        (): {"A": first, "B": 1 - first},
        ("A",): {"x": .5, "y": .5},
        ("B",): {"x": .9, "y": .1},
        **{(a, b): {END: 1.} for a in "AB" for b in "xy"},
    }


def beam(rows, width, limit=3):
    """Keep up to width unfinished prefixes and a separate best completion.

    Return (token tuple without END, probability). Callers supply every visited
    nonterminal row. Limit counts all steps, including the final END.
    """
    if any(type(n) is not int or n < 1 for n in (width, limit)):
        raise ValueError("positive integer width and limit required")
    pending = [(0., ())]
    best = None
    for _ in range(limit):
        next_rows = []
        for score, prefix in pending:
            row = rows[prefix]
            if (not all(isfinite(p) and 0 <= p <= 1 for p in row.values())
                    or not isclose(sum(row.values()), 1., abs_tol=1e-12)):
                raise ValueError("expected a normalized finite row")
            for token, p in row.items():
                if p == 0:
                    continue
                value = score + log(p)
                if token == END:
                    if best is None or value > best[0]:
                        best = (value, prefix)
                else:
                    next_rows.append((value, prefix + (token,)))
        next_rows.sort(key=lambda item: (-item[0], item[1]))
        pending = next_rows[:width]
        # Equal scores keep the first completion encountered.
        if best is not None and (not pending or pending[0][0] <= best[0]):
            break
        if not pending:
            break
    if best is None:
        raise ValueError("no completed hypothesis within limit")
    return best[1], exp(best[0])


# The accepted language is exactly one ASCII digit in square brackets.
def advance(state, token):
    """Return the next state, or None if any character violates the grammar."""
    if type(state) is not int or not 0 <= state <= 3:
        raise ValueError("unknown state")
    if not isinstance(token, str) or not token:
        raise ValueError("token must carry text or be the explicit end marker")
    if token == END:
        return 4 if state == 3 else None
    for char in token:
        if state == 0 and char == "[":
            state = 1
        elif state == 1 and char in "0123456789":
            state = 2
        elif state == 2 and char == "]":
            state = 3
        else:
            return None
    return state


def index(vocabulary):
    return {s: {token: dst for token in vocabulary
                if (dst := advance(s, token)) is not None}
            for s in range(4)}


if __name__ == "__main__":
    for width in (1, 2):
        print(width, beam(tree(), width))
    print(index(["[", "7", "]", "7]", "[5]", "77", END]))
