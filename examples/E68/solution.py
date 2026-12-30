"""E68 · 每次检查整个词元，找不到可行后缀就回退。
Constrained greedy decoding with bounded search, using the standard library.
Pass a fixed token allowlist, a trusted full-match regex, or both.
"""
import math
import re


def decode(model, *, allowed=None, pattern=None, eos="<end>",
           max_tokens=12, max_nodes=10000):
    """Return one legal path including EOS. The model maps a prefix to scores."""
    if allowed is None and pattern is None:
        raise ValueError("supply a token set or a pattern")
    if (type(max_tokens) is not int or type(max_nodes) is not int
            or not 1 <= max_tokens <= 256 or max_nodes < 1):
        raise ValueError("invalid search budget")
    whitelist = None if allowed is None else frozenset(allowed)
    rule = None if pattern is None else re.compile(pattern)
    remaining = max_nodes

    def visit(path, text):
        nonlocal remaining
        if remaining == 0:
            raise RuntimeError("node budget exhausted")
        remaining -= 1
        items = model(path)
        if any(not isinstance(token,str) or not token for token in items):
            raise ValueError("tokens must be nonempty strings")
        if any(not math.isfinite(s) and s != -math.inf for s in items.values()):
            raise ValueError("invalid logit")
        for token, score in sorted(items.items(),key=lambda pair: (-pair[1],pair[0])):
            if score == -math.inf:
                continue
            if token == eos:
                # EOS 独立处理。A candidate may end only on a full match.
                if rule is None or rule.fullmatch(text):
                    return path+(eos,)
            elif len(path) < max_tokens:
                if whitelist is not None and token not in whitelist:
                    continue
                found = visit(path+(token,),text+token)
                if found is not None:
                    return found
        return None

    result = visit((),"")
    if result is None:
        raise ValueError("dead end within the token limit")
    return result


if __name__ == "__main__":
    def scores(path):
        if not path:
            return {"A7X":12.,"A":9.,"B3":6.,"<end>":3.}
        if path == ("A",):
            return {"<end>":8.,"7":5.}
        return {"<end>":8.}

    rule = r"[A-Z][0-9]"
    assert decode(scores,pattern=rule) == ("A","7","<end>")
    assert decode(scores,pattern=rule,allowed={"B3","A7X"}) == ("B3","<end>")
    assert decode(scores,allowed={"A"}) == ("A","<end>")
    try:
        decode(scores,pattern=rule,allowed={"A"})
    except ValueError:
        pass
    else:
        raise AssertionError("incomplete match accepted")
    print(decode(scores,pattern=rule))

    for bad in (1.5, float("nan"), True):
        try:
            decode(scores, pattern=rule, max_nodes=bad)
        except ValueError:
            continue
        raise AssertionError("non-integer node budget accepted")
