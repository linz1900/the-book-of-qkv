import torch


def gradient_trace(gains):
    h = torch.tensor([1.0, -1.0], requires_grad=True)
    entries = [None] * (len(gains) + 1)
    handles = []

    def watch(tensor, index):
        def record(grad):
            entries[index] = grad.norm().item()

        handles.append(tensor.register_hook(record))

    try:
        watch(h, 0)
        for i, gain in enumerate(gains, 1):
            h = gain * h
            watch(h, i)
        h.sum().backward()
    finally:
        for handle in handles:
            handle.remove()
    return [n / entries[-1] for n in entries]


down = gradient_trace([0.5] * 4)
up = gradient_trace([2.0] * 4)
