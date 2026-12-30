import torch
from torch.nn.functional import scaled_dot_product_attention


def scores(ids, table):
    x = table[ids][None, None]  # batch, head, position, channel
    h = scaled_dot_product_attention(x, x, x, is_causal=True)
    return h[0, 0] @ table.T


def generate(prompt, table, steps):
    ids = prompt.clone()
    calls = []
    for _ in range(steps):
        calls.append(len(ids))
        new = scores(ids, table)[-1].argmax().reshape(1)
        ids = torch.cat((ids, new))
    return ids, calls
