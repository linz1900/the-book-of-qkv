import torch


def grouped(q, k, v):
    # q: [H, D], k and v: [G, T, D]
    h, d = q.shape
    g = len(k)
    if g < 1 or h % g or k.shape != v.shape or k.size(-1) != d:
        raise ValueError("invalid head geometry")
    queries = q.reshape(g, h // g, 1, d)
    scores = queries @ k[:, None].transpose(-1, -2) / d**0.5
    return (scores.softmax(-1) @ v[:, None]).reshape(h, d)
