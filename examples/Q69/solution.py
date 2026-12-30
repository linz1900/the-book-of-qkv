"""可配置规则与去内容审计。Configurable rules with content-free audit logs."""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
import re
from typing import Callable, Iterable
import unicodedata


@dataclass(frozen=True)
class Rule:
    code: str
    action: str
    match: Callable[[frozenset[str]], bool]


def words(text: str) -> frozenset[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return frozenset(re.findall(r"\w+", normalized))


def blacklist(code: str, action: str, tokens: Iterable[str]) -> Rule:
    """整词命中。For multiple languages, replace this toy tokenizer as needed."""
    if isinstance(tokens, (str, bytes)):
        raise ValueError("pass a collection of words, not a string")
    banned = set()
    for token in tokens:
        if not isinstance(token,str):
            raise ValueError("expected text")
        parts = re.findall(r"\w+",unicodedata.normalize("NFKC",token).casefold())
        if len(parts) != 1:
            raise ValueError("single-token entries only")
        banned.update(parts)
    if not banned:
        raise ValueError("empty list")
    return Rule(code, action, lambda seen: not banned.isdisjoint(seen))


class Gate:
    """First matching rule decides. Count all hits separately.
    按规则顺序定最终处置，命中次数另计。这里只演示虚构业务规则。
    """
    def __init__(self, version: str, rules: list[Rule]):
        if (not isinstance(version,str) or not version or not isinstance(rules,(list,tuple))
            or not rules or any(not isinstance(r,Rule) or not isinstance(r.code,str)
                or not isinstance(r.action,str) or not callable(r.match) for r in rules)):
            raise ValueError("missing version or rules")
        if len({r.code for r in rules}) != len(rules):
            raise ValueError("duplicate rule code")
        for rule in rules:
            if not rule.code or rule.code == "PASS" or rule.action not in {"review","quarantine"}:
                raise ValueError("invalid rule")
        self.version = version
        self.rules = tuple(rules)
        self.hits, self.decisions = Counter(), Counter()
        self.log = []

    def check(self, sample_id: int, text: str) -> str:
        if type(sample_id) is not int or not isinstance(text, str):
            raise ValueError("numeric opaque id and string required")
        parts = words(text)
        matches = [rule for rule in self.rules if rule.match(parts)]
        action, code = ("pass", "PASS") if not matches else (matches[0].action, matches[0].code)
        self.hits.update(rule.code for rule in matches)
        self.decisions[code] += 1
        self.log.append((sample_id, self.version, code))
        return action

    def filter(self, rows: Iterable[tuple[int,str]]):
        for sample_id, text in rows:
            if self.check(sample_id, text) == "pass":
                yield sample_id, text


if __name__ == "__main__":
    gate = Gate("v3", [blacklist("H1", "quarantine", ["hold"]),
                       blacklist("C1", "review", ["check"]),
                       Rule("E1", "review", lambda tokens: not tokens)])
    rows = [(7,"Check, (hold)!"), (8,"household"), (9,"?"), (10,"ＣＨＥＣＫ check")]
    assert list(gate.filter(rows)) == [rows[1]]
    assert gate.hits == Counter(H1=1, C1=2, E1=1)
    assert gate.decisions == Counter(H1=1, C1=1, E1=1, PASS=1)
    assert gate.log[0] == (7, "v3", "H1")
    assert "household" not in repr(gate.log)
    print(gate.log, gate.hits)
