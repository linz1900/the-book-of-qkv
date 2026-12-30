def gae(rewards, values, gamma, lam, terminated):
    if len(values) != len(rewards) + 1:
        raise ValueError("include a next-state value")
    if not (0 <= gamma <= 1 and 0 <= lam <= 1):
        raise ValueError("invalid decay")
    out = [0.0] * len(rewards)
    tail = 0.0
    for t in reversed(range(len(rewards))):
        terminal = terminated and t == len(rewards) - 1
        following = 0.0 if terminal else values[t + 1]
        delta = rewards[t] + gamma * following - values[t]
        tail = delta + gamma * lam * tail
        out[t] = tail
    return out
