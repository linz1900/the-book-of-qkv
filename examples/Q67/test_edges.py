from collections import Counter
from solution import lexical_score, select


def test_weights_rescale_and_duplicate_text_keeps_multiplicity():
    sources = {"a": ["red red blue blue green"] * 7,
               "b": [f"a b c {i}" for i in range(5)],
               "c": ["z y x w"] * 2}
    result = select(sources, {"a": 4, "b": 2, "c": 0}, lexical_score, .6)
    assert result == select(sources, {"a": 2, "b": 1, "c": 0}, lexical_score, .6)
    chosen, spare, stats = result
    assert len(chosen) == 9
    for i in range(0, 9, 3):
        assert Counter(k for k, _ in chosen[i:i+3]) == {"a": 2, "b": 1}
    for k, n in zip("abc", (1, 2, 2)):
        assert len(spare[k]) == stats[k]["surplus"] == n
        selected = [v for key, v in chosen if key == k]
        assert Counter(selected + spare[k]) == Counter(sources[k])
