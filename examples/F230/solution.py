from copy import deepcopy
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.benchmark import Timer


class Teacher(nn.Module):
    def forward(self, x):
        a, b = x.unbind(-1)
        return torch.stack([2 * a, 2 * b, -a - b + 1.6 * a * b], dim=-1)


def fit(base, x, y, targets, alpha):
    model = deepcopy(base)
    opt = torch.optim.SGD(model.parameters(), lr=0.2)
    for _ in range(10):
        for batch in range(4):
            ids = slice(16 * batch, 16 * (batch + 1))
            z = model(x[ids])
            hard = F.cross_entropy(z, y[ids])
            soft = F.kl_div(
                (z / 2).log_softmax(-1), targets[ids], reduction="batchmean"
            )
            opt.zero_grad()
            ((1 - alpha) * hard + 4 * alpha * soft).backward()
            opt.step()
    return model


@torch.inference_mode()
def report(model, x, y):
    model.eval()
    logits = model(x)
    bench = Timer("model(x)", globals={"model": model, "x": x}, num_threads=1)
    run = bench.blocked_autorange(min_run_time=0.1)
    return dict(
        acc=(logits.argmax(-1) == y).float().mean().item(),
        ce=F.cross_entropy(logits, y).item(),
        median_us=run.median * 1e6,
        iqr_us=run.iqr * 1e6,
    )
