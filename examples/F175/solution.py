import torch


def measure(batch, layers, heads, width, used, capacity):
    if not 0 <= used <= capacity:
        raise ValueError("invalid cache length")
    cache = torch.empty(
        2, layers, batch, heads, capacity, width, dtype=torch.float16
    )
    active = cache[..., :used, :]
    live = active.numel() * active.element_size()
    return live, active.untyped_storage().nbytes()
