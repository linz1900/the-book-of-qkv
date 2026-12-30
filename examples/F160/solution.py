import torch


def ratios(new_logits, old_logp, sampled, valid):
    if new_logits.shape[:-1] != old_logp.shape or not (
        old_logp.shape == sampled.shape == valid.shape
    ):
        raise ValueError("one action per time step")
    if valid.dtype != torch.bool or not valid.any():
        raise ValueError("expected at least one valid action")
    # Index only valid rows before gathering possibly padded action IDs.
    logp = new_logits[valid].log_softmax(-1)
    chosen = logp.gather(1, sampled[valid][:, None]).squeeze(1)
    previous = old_logp[valid].detach()
    if not (torch.isfinite(chosen).all() and torch.isfinite(previous).all()):
        raise ValueError("non-finite log probability")
    return (chosen - previous).exp()
