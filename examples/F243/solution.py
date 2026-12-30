import numpy as np

try:
    from numba import cuda, config
except ImportError:
    cuda = None


def offset(n, s, rep):
    if s not in (1, 2, 4, 8) or n < 1:
        raise ValueError("unsupported geometry")
    windows = 8 // s
    return (rep % windows) * n * s + (rep // windows) % s


if cuda is not None:

    @cuda.jit
    def read_stride(x, y, start, stride):
        i = cuda.grid(1)
        if i < y.size:
            y[i] = x[start + i * stride]


def gpu_rates(n=2**22, reps=32):
    host = np.arange(8 * n, dtype=np.float32)
    src = cuda.to_device(host)
    dst = cuda.device_array(n, dtype=np.float32)
    blocks = (n + 255) // 256
    rates = {}
    for s in (1, 2, 4, 8):
        for _ in range(4):
            read_stride[blocks, 256](src, dst, 0, s)
        starts = [offset(n, s, r) for r in range(reps)]
        a, b = cuda.event(timing=True), cuda.event(timing=True)
        a.record()
        for start in starts:
            read_stride[blocks, 256](src, dst, start, s)
        b.record()
        b.synchronize()
        ms = cuda.event_elapsed_time(a, b) / reps
        rates[s] = 2 * n * host.itemsize / (ms * 1e6)
        last = starts[-1]
        np.testing.assert_array_equal(
            dst.copy_to_host(), host[last : last + s * n : s]
        )
    return rates
