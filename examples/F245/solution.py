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
    def bias_relu(X, B, Y, N, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < N
        x = tl.load(X + i, mask=valid, other=0.0)
        b = tl.load(B + (i % WIDTH), mask=valid, other=0.0)
        tl.store(Y + i, tl.maximum(x + b, 0.0), mask=valid)


def compare(x, bias):
    if x.ndim != 2 or bias.shape != (x.shape[1],):
        raise ValueError("one bias per column required")
    x, bias = x.contiguous(), bias.contiguous()
    tmp, split, fused = (torch.empty_like(x) for _ in range(3))

    def separate():
        torch.add(x, bias, out=tmp)
        torch.clamp_min(tmp, 0.0, out=split)

    separate()
    if not x.is_cuda:
        return split, (x + bias).relu(), None
    if triton is None:
        raise RuntimeError("Triton required on GPU")
    grid = (triton.cdiv(x.numel(), 256),)

    def combined():
        bias_relu[grid](
            x, bias, fused, x.numel(), WIDTH=x.shape[1], BLOCK=256
        )

    def measure(fn, repeats=100):
        for _ in range(5):
            fn()
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            fn()
        stop.record()
        stop.synchronize()
        return start.elapsed_time(stop) / repeats

    timings = {
        "separate_ms": measure(separate),
        "fused_ms": measure(combined),
    }
    return split, fused, timings
