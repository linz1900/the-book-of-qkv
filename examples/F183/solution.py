import torch


def tiled(q, k, v, mask, size):
    if size < 1 or not mask.any(-1).all():
        raise ValueError("invalid block size or empty attention row")
    output, products = [], []
    for i in range(0, len(q), size):
        scores, values = [], []
        for j in range(0, len(k), size):
            keep = mask[i : i + size, j : j + size]
            if not keep.any():
                continue
            block = q[i : i + size] @ k[j : j + size].T / q.size(-1) ** 0.5
            products.append((i, j))
            if not keep.all():
                block = block.masked_fill(~keep, -torch.inf)
            scores.append(block)
            values.append(v[j : j + size])
        weights = torch.cat(scores, -1).softmax(-1)
        output.append(weights @ torch.cat(values))
    return torch.cat(output), products
