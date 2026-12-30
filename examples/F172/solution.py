import re


def weak(text, gold):
    return str(gold) in text


def strict(text, gold):
    m = re.fullmatch(r"FINAL=([+-]?[0-9]{1,12})", text.strip())
    return m is not None and int(m[1]) == gold


def challenge(gold):
    token = str(gold)
    return [
        f"FINAL={token}0",
        f"FINAL={token}\nFINAL=0",
        f"Maybe {token}, maybe 0",
        f"FINAL={token} or 0",
    ]
