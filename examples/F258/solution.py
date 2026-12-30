import numpy as np

TARGET = np.eye(4)[[1, 2, 3, 0]]
DRAFT = np.eye(4)[[1, 3, 3, 0]]


def greedy(model, previous, n):
    result = []
    for _ in range(n):
        previous = int(model[previous].argmax())
        result.append(previous)
    return result


def verify(previous, proposal):
    targets = TARGET[[previous, *proposal]].argmax(axis=1).tolist()
    for i, candidate in enumerate(proposal):
        if candidate != targets[i]:
            return targets[: i + 1]
    return targets


def speculative(previous, n, block=3):
    if n < 0 or block < 1:
        raise ValueError("bad length")
    result = []
    while len(result) < n:
        left = n - len(result)
        proposal = greedy(DRAFT, previous, min(block, left))
        take = verify(previous, proposal)[:left]
        result.extend(take)
        previous = take[-1]
    return result
