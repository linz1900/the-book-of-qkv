import torch


def summarize(start, peak):
    if not 0 <= start <= peak:
        raise ValueError("invalid byte counts")
    return peak, peak - start


def phase(fn):
    c = torch.cuda
    c.synchronize()
    before = c.memory_allocated()
    c.reset_peak_memory_stats()
    result = fn()
    c.synchronize()
    return result, summarize(before, c.max_memory_allocated())


def measure():
    if not torch.cuda.is_available():
        return None
    model = torch.nn.Linear(256, 128, device="cuda")
    opt = torch.optim.Adam(model.parameters())
    x = torch.ones(32, 256, device="cuda")
    rows = []
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        loss, f = phase(lambda: model(x).square().mean())
        _, b = phase(loss.backward)
        _, u = phase(opt.step)
        rows.append([f, b, u])
        del loss
    return rows
