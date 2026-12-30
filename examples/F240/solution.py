import time
import torch


def measure(a, b, repeats=20):
    if repeats < 1:
        raise ValueError("need at least one product")
    out = a.new_empty(a.shape[0], b.shape[1])
    for _ in range(5):
        torch.mm(a, b, out=out)
    if a.is_cuda:
        stream = torch.cuda.current_stream(a.device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        stream.synchronize()
        start.record(stream)
    t0 = time.perf_counter()
    for _ in range(repeats):
        torch.mm(a, b, out=out)
    host_ms = (time.perf_counter() - t0) * 1000 / repeats
    stream_ms = None
    if a.is_cuda:
        end.record(stream)
        end.synchronize()
        stream_ms = start.elapsed_time(end) / repeats
    return out, host_ms, stream_ms
