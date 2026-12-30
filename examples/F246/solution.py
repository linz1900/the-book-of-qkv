import torch


def online_softmax(x, block):
    if (
        x.ndim != 1
        or x.numel() == 0
        or block <= 0
        or not torch.isfinite(x).all()
    ):
        raise ValueError(
            "need a nonempty finite vector and positive block size"
        )
    m = x.new_tensor(-torch.inf)
    denom = x.new_zeros(())
    for chunk in x.split(block):
        new_m = torch.maximum(m, chunk.max())
        denom = denom * (m - new_m).exp() + (chunk - new_m).exp().sum()
        m = new_m
    return torch.cat([(chunk - m).exp() / denom for chunk in x.split(block)])
