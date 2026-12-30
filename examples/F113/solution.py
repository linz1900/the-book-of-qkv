import statistics
import time
import torch
from torch.utils.checkpoint import checkpoint


def compare(device):
    torch.manual_seed(8)
    model = torch.nn.Sequential(
        *[
            torch.nn.Sequential(torch.nn.Linear(128, 128), torch.nn.GELU())
            for _ in range(6)
        ]
    ).to(device)
    x = torch.randn(256, 128, device=device)
    cuda = device == "cuda"

    def run(use):
        model.zero_grad(set_to_none=True)
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        y = checkpoint(model, x, use_reentrant=False) if use else model(x)
        y.square().mean().backward()
        if cuda:
            torch.cuda.synchronize()
        dt = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated() if cuda else None
        grads = [p.grad.detach().cpu().clone() for p in model.parameters()]
        return dt, peak, grads

    a, b = run(False), run(True)
    for u, v in zip(a[2], b[2]):
        torch.testing.assert_close(u, v)
    rows = {False: [], True: []}
    for use in [False, True, True, False] * 3:
        rows[use].append(run(use)[:2])
    return {
        k: (
            statistics.median(t for t, _ in v),
            statistics.median(m for _, m in v) if cuda else None,
        )
        for k, v in rows.items()
    }
