import torch


def roundtrip(values):
    x = torch.tensor(values, dtype=torch.float32)
    if not torch.isfinite(x).all():
        raise ValueError("expected finite FP32 input")
    y = x.half().float()
    return y, torch.isinf(y), (x != 0) & (y == 0), (x - y).abs()
