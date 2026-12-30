import torch


def visibility(src, tgt):
    full = torch.ones(src, src, dtype=torch.bool)
    causal = torch.ones(tgt, tgt, dtype=torch.bool).tril()
    cross = torch.ones(tgt, src, dtype=torch.bool)
    return {
        "classification": full,
        "translation source": full,
        "translation target": causal,
        "translation cross": cross,
        "continuation": torch.ones_like(full).tril(),
    }
