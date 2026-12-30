import numpy as np

try:
    from numba import cuda, config
except ImportError:
    cuda = None

if cuda is not None:

    @cuda.jit
    def add_kernel(a, b, out, n):
        i = cuda.grid(1)
        if i < n:
            out[i] = a[i] + b[i]


def add_checked(a, b, use_gpu=False):
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("matching vectors required")
    n, threads = len(a), 256
    blocks = (n + threads - 1) // threads
    out = np.full(n + 1, -999.0, dtype=np.float32)
    if n and use_gpu:
        da, db, dc = map(cuda.to_device, (a, b, out))
        add_kernel[blocks, threads](da, db, dc, n)
        out = dc.copy_to_host()
    elif n:
        for block in range(blocks):
            for lane in range(threads):
                i = block * threads + lane
                if i < n:
                    out[i] = a[i] + b[i]
    return out, blocks
