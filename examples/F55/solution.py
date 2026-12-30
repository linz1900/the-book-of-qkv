import statistics
import time
import torch


def benchmark(x, y, size, repeats=5):
    n, d = x.shape
    if size < 1 or n % size or repeats < 1:
        raise ValueError("use equal batches and at least one timed run")
    w = x.new_zeros(d, requires_grad=True)
    batches = list(zip(x.split(size), y.split(size)))

    def run():
        grads = []
        for a, b in batches:
            loss = (a @ w - b).square().mean()
            (g,) = torch.autograd.grad(loss, w)
            grads.append(g)
        return torch.stack(grads)

    sample = run()
    seconds = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        run()
        seconds.append(time.perf_counter() - t0)
    spread = (min(seconds), statistics.median(seconds), max(seconds))
    return sample, spread, n / spread[1]
