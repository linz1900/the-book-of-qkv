import torch


def append_greedy(ids, logits):
    if ids.ndim != 2 or ids.shape[1] == 0:
        raise ValueError("expected nonempty unpadded prompts")
    if logits.ndim != 3 or logits.shape[:2] != ids.shape:
        raise ValueError("expected one vocabulary row per input token")
    next_ids = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    return torch.cat((ids, next_ids), dim=1)
