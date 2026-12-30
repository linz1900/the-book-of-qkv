import torch


def roofline(item_bytes, peak_gflops, peak_gbs):
    intensity = 1 / (3 * item_bytes)
    return intensity, min(peak_gflops, intensity * peak_gbs)


def bandwidth(n, item_bytes, ms):
    if ms <= 0:
        raise ValueError("elapsed time must be positive")
    return 3 * n * item_bytes / (ms * 1e6)


def vector_add(device, n, repeats=30):
    a = torch.ones(n, device=device, dtype=torch.float32)
    b, c = a * 2, torch.empty_like(a)
    for _ in range(5):
        torch.add(a, b, out=c)
    if not a.is_cuda:
        return c, None
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    stream = torch.cuda.current_stream(a.device)
    begin.record(stream)
    for _ in range(repeats):
        torch.add(a, b, out=c)
    end.record(stream)
    end.synchronize()
    ms = begin.elapsed_time(end) / repeats
    return c, bandwidth(n, c.element_size(), ms)
