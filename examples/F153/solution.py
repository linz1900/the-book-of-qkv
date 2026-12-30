from random import Random


def rollout(seed, limit):
    rng = Random(seed)
    prefix = ("2+2?",)
    history = []
    for _ in range(limit):
        if len(prefix) == 1:
            token = rng.choices(["4", "5"], weights=[3, 1])[0]
        else:
            token = "<eos>"
        done = token == "<eos>"
        reward = int(done and prefix[1:] == ("4",))
        history.append((prefix, token, reward))
        if done:
            return history, "terminated"
        prefix += (token,)
    return history, "truncated"
