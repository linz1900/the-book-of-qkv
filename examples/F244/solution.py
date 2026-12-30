import torch

triton = None
if torch.cuda.is_available():
    try:
        import triton
        import triton.language as tl
    except ImportError:
        triton = None

if triton is not None:

    @triton.jit
    def vector_sum(X, Y, Z, N, BLOCK: tl.constexpr):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = idx < N
        x = tl.load(X + idx, mask=valid, other=0.0)
        y = tl.load(Y + idx, mask=valid, other=0.0)
        tl.store(Z + idx, x + y, mask=valid)


def add(x, y):
    if x.ndim != 1 or x.shape != y.shape or x.device != y.device:
        raise ValueError("matching vectors required")
    if not x.is_contiguous() or not y.is_contiguous():
        raise ValueError("need contiguous inputs")
    n, block = x.numel(), 128
    out = x.new_full((n + 1,), -777.0)
    if n and x.is_cuda:
        if triton is None:
            raise RuntimeError("Triton required on GPU")
        grid = (triton.cdiv(n, block),)
        vector_sum[grid](x, y, out, n, BLOCK=block)
    else:
        for start in range(0, n, block):
            i = start + torch.arange(block)
            i = i[i < n]
            out[i] = x[i] + y[i]
    return out
