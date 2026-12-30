import torch


def completion_logp(logits, ids, answer):
    # ids contain real vocabulary indices, including at padded slots.
    if logits.shape[:2] != ids.shape or ids.shape != answer.shape:
        raise ValueError("batch and time must match")
    if answer.dtype != torch.bool or answer[:, 0].any():
        raise ValueError("need a prompt or BOS before the answer")
    keep = answer[:, 1:]
    if not keep.any(1).all():
        raise ValueError("empty completion")
    dist = logits[:, :-1].log_softmax(-1)
    observed = dist.gather(-1, ids[:, 1:, None]).squeeze(-1)
    return observed.masked_fill(~keep, 0.0).sum(1)
