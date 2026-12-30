"""Controlled retrieval experiment with an inspectable rule-based reader.

Rows of evidence are synthetic triples (station, service, platform). Rank by
query-field matches, preserving corpus order for ties. Injection, truncation and
reading are separate operations. 'Supported' is a literal exact-match test.
"""
from dataclasses import asdict, dataclass
from itertools import product

QUESTION = ("Blue", "R7")
TRUTH = "4"
GOLD = (*QUESTION, TRUTH)
CONFLICT = (*QUESTION, "9")
DEMO = ("Oak", "S2", "6")
CORPUS = (("Blue", "R2", "1"), GOLD, ("Grey", "R7", "5"))
MODES = ("none", "retrieve", "oracle", "conflict")


def retrieve(corpus):
    def score(row):
        return sum(a == b for a, b in zip(QUESTION, row[:2]))
    return sorted(corpus, key=score, reverse=True)


@dataclass(frozen=True)
class Run:
    mode: str
    demo: bool
    retrieved: tuple
    shown: tuple
    prompt: tuple
    answer: str
    supported: bool
    correct: bool
    formatted: bool


def run(mode, demo=False, keep=True, follow=True, corpus=CORPUS):
    if mode not in MODES:
        raise ValueError("unknown evidence condition")
    if any(type(v) is not bool for v in (demo, keep, follow)):
        raise TypeError("switches must be Boolean")
    if any(len(r) != 3 for r in corpus):
        raise ValueError("expected station/service/platform triples")
    rows = tuple(retrieve(corpus)[:1]) if mode == "retrieve" else ()
    chosen = {"none": (), "retrieve": rows, "oracle": (GOLD,), "conflict": (CONFLICT,)}[mode]
    shown = chosen if keep else ()
    # Equal slot budgets. Blank slots pad the prompt, carrying no evidence.
    demo_slot = (*DEMO[:2], "P-" + DEMO[2]) if demo else ("_",) * 3
    evidence_slot = shown[0] if shown else ("_",) * 3
    prompt = (*demo_slot, *evidence_slot, *QUESTION)
    assert len(prompt) == 8
    # The baseline guesses 4 even if no supporting text was seen.
    field = next((r[2] for r in shown if r[:2] == QUESTION), None)
    value = field if follow and field is not None else "4"
    answer = ("P-" if demo_slot[2].startswith("P-") else "") + value
    return Run(mode, demo, rows, shown, prompt, answer,
               (*QUESTION, value) in shown, value == TRUTH, answer.startswith("P-"))


if __name__ == "__main__":
    for mode, demo in product(MODES, (False, True)):
        print(asdict(run(mode, demo)))

