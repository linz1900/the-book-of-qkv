def supervised(turns, last_only=False):
    # 1 = user, 2 = assistant, 3 = end of turn
    last = max(
        (j for j, (role, _) in enumerate(turns) if role == "assistant"),
        default=-1,
    )
    ids, labels = [], []
    for j, (role, words) in enumerate(turns):
        marker = {"user": 1, "assistant": 2}[role]
        body = [*words, 3]
        keep = role == "assistant" and (not last_only or j == last)
        ids.extend([marker, *body])
        labels.extend([-100, *(body if keep else [-100] * len(body))])
    return ids, labels
