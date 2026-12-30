import torch
import torch.nn.functional as F


def correlate(image, kernel):
    h, w = image.shape
    a, b = kernel.shape
    if not (0 < a <= h and 0 < b <= w):
        raise ValueError("kernel must fit inside image")
    rows = []
    for y in range(h - a + 1):
        row = []
        for x in range(w - b + 1):
            patch = image[y : y + a, x : x + b]
            row.append((patch * kernel).sum())
        rows.append(torch.stack(row))
    return torch.stack(rows)
