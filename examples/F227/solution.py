import torch


def losses(logits, teacher, label):
    if logits.ndim != 1 or teacher.shape != logits.shape:
        raise ValueError("expected matching class vectors")
    if (teacher < 0).any() or not torch.isclose(
        teacher.sum(), teacher.new_tensor(1.0)
    ):
        raise ValueError("invalid distribution")
    logp = logits.log_softmax(0)
    return -logp[label], -(teacher * logp).sum()
