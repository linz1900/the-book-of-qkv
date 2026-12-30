from time import sleep
import torch
from torch.profiler import profile, record_function, ProfilerActivity


def train_step(x, weight):
    weight.grad = None
    y = x @ weight
    y.square().mean().backward()
    with torch.no_grad():
        weight.add_(weight.grad, alpha=-0.01)
    return y.detach()


def timeline(trace_path=None):
    gpu = torch.cuda.is_available()
    device = "cuda" if gpu else "cpu"
    batches = [
        torch.full((128, 128), float(i + 1), pin_memory=gpu) for i in range(3)
    ]
    weight = torch.eye(128, device=device, requires_grad=True)
    activities = [ProfilerActivity.CPU]
    stamps = []
    if gpu:
        activities.append(ProfilerActivity.CUDA)
        train_step(
            batches[0].cuda(), weight.detach().clone().requires_grad_()
        )
        torch.cuda.synchronize()
        stamps = [
            (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            for _ in batches
        ]
    with profile(activities=activities) as prof:
        for i in range(3):
            with record_function("fetch"):
                if i == 1:
                    sleep(0.015)
                host = batches[i]
            with record_function("copy"):
                if gpu:
                    stamps[i][0].record()
                x = host.to(device, non_blocking=gpu, copy=True)
            with record_function("compute"):
                y = train_step(x, weight)
                if gpu:
                    stamps[i][1].record()
        if gpu:
            torch.cuda.synchronize()
    if trace_path:
        prof.export_chrome_trace(trace_path)
    host_ms = {
        name: [
            e.cpu_time_total / 1000 for e in prof.events() if e.name == name
        ]
        for name in ("fetch", "copy", "compute")
    }
    gaps = [a[1].elapsed_time(b[0]) for a, b in zip(stamps, stamps[1:])]
    return y.cpu(), host_ms, gaps
