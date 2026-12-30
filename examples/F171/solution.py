import re
from collections import Counter


def assess(rows, checker):
    log = []
    for key, text, gold in rows:
        match = re.fullmatch(r"FINAL=([+-]?[0-9]{1,12})", text.strip())
        entry = dict(id=key, raw=text, parsed=None)
        if not match:
            entry.update(status="parse_error")
        else:
            entry["parsed"] = int(match[1])
            try:
                ok = checker(key, entry["parsed"], gold)
            except (TimeoutError, ConnectionError) as error:
                entry.update(
                    status="checker_error", reason=type(error).__name__
                )
            else:
                if type(ok) is not bool:
                    raise TypeError("expected a boolean verdict")
                entry.update(status="correct" if ok else "wrong")
        log.append(entry)
    n = Counter(x["status"] for x in log)
    valid = n["correct"] + n["wrong"]
    accuracy = n["correct"] / valid if valid else None
    coverage = valid / len(log) if log else None
    return log, valid, accuracy, coverage
