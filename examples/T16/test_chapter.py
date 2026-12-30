"""Section 16.3. Accept exactly [digit,digit] and a separate end marker."""
from functools import lru_cache
import unittest
from solution import END, advance

DIGITS = '0123456789'
PATTERN = ('[', DIGITS, ',', DIGITS, ']')


def read_token(state, token):
    if token == END:
        return len(PATTERN) + 1 if state == len(PATTERN) else None
    if not token:
        raise ValueError("an ordinary token must contain text")
    for ch in token:
        if state >= len(PATTERN) or ch not in PATTERN[state]:
            return None
        state += 1
    return state


def feasible(prefix, vocab, budget):
    """Count content pieces only. An additional slot for END is reserved."""
    if budget < 0:
        raise ValueError("negative token budget")
    state = read_token(0, prefix) if prefix else 0
    if state is None or state > len(PATTERN):
        raise ValueError("invalid prefix")
    if END not in vocab:
        return []

    @lru_cache(None)
    def finish(pos, remaining):
        if pos == len(PATTERN):
            return True
        return remaining > 0 and any(
            nxt is not None and finish(nxt, remaining - 1)
            for nxt in (read_token(pos, tok) for tok in vocab if tok != END)
        )

    if budget == 0 or state == len(PATTERN):
        return [END] if state == len(PATTERN) else []
    return [tok for tok in vocab if tok != END
            and (nxt := read_token(state, tok)) is not None
            and finish(nxt, budget - 1)]


class TwoDigits(unittest.TestCase):
    def test_one_digit_grammar_changes_the_decision(self):
        self.assertEqual(advance(1, '1]'), 3)
        self.assertIsNone(read_token(1, '1]'))

    def test_entire_token_and_remaining_slots(self):
        vocab = [',7]0', ',7]', ',7', ']', END]
        self.assertEqual(feasible('[1', vocab, 2), [',7]', ',7'])
        self.assertEqual(feasible('[1', vocab, 1), [',7]'])
        self.assertEqual(feasible('[1', [',7', ']', END], 1), [])
        self.assertEqual(feasible('[1,7]', vocab, 0), [END])
        self.assertEqual(feasible('[1', [',7]'], 1), [])


if __name__ == "__main__":
    unittest.main()
