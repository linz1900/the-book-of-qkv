import io
import torch


def draws(weights, rng, count):
    return [
        int(torch.multinomial(weights, 1, replacement=True, generator=rng))
        for _ in range(count)
    ]


def checkpoint(rng):
    data = io.BytesIO()
    torch.save(rng.get_state(), data)
    return data.getvalue()


def restore(data):
    state = torch.load(
        io.BytesIO(data), weights_only=True, map_location="cpu"
    )
    return torch.Generator(device="cpu").set_state(state)
