import torch


def inventory(model, opt):
    def size(t):
        return t.numel() * t.element_size() if torch.is_tensor(t) else 0

    params = list(model.parameters())
    moments = counters = 0
    for state in opt.state.values():
        for key, value in state.items():
            if key == "step":
                counters += size(value)
            else:
                moments += size(value)
    return (
        sum(map(size, params)),
        sum(size(p.grad) for p in params),
        moments,
        counters,
    )
