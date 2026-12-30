import re
from fractions import Fraction

DECIMAL = re.compile(r"[+-]?[0-9]{1,32}(?:\.[0-9]{1,32})?")


def verify(text, gold, tolerance="0.01"):
    if not DECIMAL.fullmatch(gold) or not DECIMAL.fullmatch(tolerance):
        raise ValueError("invalid scoring configuration")
    tol = Fraction(tolerance)
    if tol < 0:
        raise ValueError("negative tolerance")
    if text is None or not text.strip() or text.strip() == "FINAL=":
        return None, "missing"
    found = re.fullmatch(r"FINAL=([^\r\n]+)", text.strip())
    raw = found[1] if found else None
    if raw is None or not DECIMAL.fullmatch(raw):
        return raw, "invalid"
    ok = abs(Fraction(raw) - Fraction(gold)) <= tol
    return raw, "correct" if ok else "wrong"
