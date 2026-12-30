from statistics import median
from time import perf_counter_ns
import torch
from torch import nn
from torch.nn.functional import cross_entropy


class SumSign(nn.Module):
    def __init__(self):
        super().__init__()
        self.enter = nn.Linear(1, 8)
        self.block = nn.TransformerEncoderLayer(
            8, 2, 16, dropout=0.0, batch_first=True, norm_first=True
        )
        self.read = nn.Linear(8, 2)

    def forward(self, x, depth):
        h = self.enter(x)
        for _ in range(depth):
            h = self.block(h)
        return self.read(h.mean(1))


def fit(x, y):
    model = SumSign()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(30):
        optimizer.zero_grad()
        cross_entropy(model(x, 2), y).backward()
        optimizer.step()
    return model.eval().requires_grad_(False)


@torch.inference_mode()
def evaluate(model, x, y):
    rows, previous = [], None
    for depth in range(1, 6):
        model(x, depth)
        times = []
        for _ in range(7):
            start = perf_counter_ns()
            logits = model(x, depth)
            times.append((perf_counter_ns() - start) / 1e6)
        pred = logits.argmax(1)
        flips = (
            None
            if previous is None
            else (pred != previous).float().mean().item()
        )
        rows.append(
            (
                depth,
                cross_entropy(logits, y).item(),
                (pred == y).float().mean().item(),
                flips,
                median(times),
            )
        )
        previous = pred
    return rows
