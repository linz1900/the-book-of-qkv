import re
import unicodedata
from collections import Counter


def words(s):
    normalized = unicodedata.normalize("NFKC", s).casefold()
    return set(re.findall(r"\w+", normalized))


def screen(question, training, cutoff):
    q = words(question)
    if not q or not 0 <= cutoff <= 1:
        raise ValueError("invalid query or cutoff")
    candidates, counts = [], Counter()
    for doc, text, duplicate in training:
        w = words(text)
        score = len(q & w) / len(q | w)
        flagged = score >= cutoff
        if flagged:
            candidates.append(
                {"id": doc, "query": question, "text": text, "score": score}
            )
        kind = ("T" if flagged == duplicate else "F") + (
            "P" if flagged else "N"
        )
        counts[kind] += 1
    return candidates, counts
