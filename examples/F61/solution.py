import numpy as np


def evaluate(users, labels, grouped, folds=3):
    ids = np.arange(len(users))
    if grouped:
        blocks = np.array_split(np.unique(users), folds)
        valid_sets = [ids[np.isin(users, block)] for block in blocks]
    else:
        rng = np.random.default_rng(17)
        valid_sets = np.array_split(rng.permutation(ids), folds)
    results = []
    for valid in valid_sets:
        train = np.setdiff1d(ids, valid)
        lookup = dict(zip(users[train], labels[train]))
        overlap = set(users[train]) & set(users[valid])
        pred = np.array([lookup.get(u, 0) for u in users[valid]])
        results.append((valid, overlap, (pred == labels[valid]).mean()))
    return results
