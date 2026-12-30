import torch
from torch.utils.benchmark import Timer


def compare(rows, batch, density, seed=11):
    rng = torch.Generator().manual_seed(seed)
    w = torch.randn(rows, 256, generator=rng)
    w *= torch.rand(rows, 256, generator=rng) < density
    x = torch.randn(256, batch, generator=rng)
    sparse = w.to_sparse_csr()
    torch.testing.assert_close(sparse @ x, w @ x, atol=5e-5, rtol=1e-4)

    def measure(a):
        timer = Timer("a @ x", globals={"a": a, "x": x}, num_threads=1)
        return 1e6 * timer.blocked_autorange(min_run_time=0.08).median

    dense_us, csr_us = measure(w), measure(sparse)
    return w.count_nonzero().item(), dense_us, csr_us, dense_us / csr_us
