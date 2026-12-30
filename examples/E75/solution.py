"""Use a stable ID to address histories as active rows disappear."""
def decode(names, rounds, eos=0):
    active = list(names)
    try:
        histories = {k: [] for k in active}
    except TypeError as exc:
        raise ValueError("IDs must be hashable") from exc
    if len(histories) != len(active):
        raise ValueError("duplicate IDs")
    it = iter(rounds)
    end = object()
    while active:
        tokens = next(it, end)
        if tokens is end:
            break
        try:
            tokens = list(tokens)
        except TypeError as exc:
            raise ValueError("each round must supply a token sequence") from exc
        if len(tokens) != len(active):
            raise ValueError("expected one token per live row")
        keep = []
        for name, token in zip(active,tokens):
            histories[name].append(token)
            if token != eos:
                keep.append(name)
        active = keep
    return histories, active
