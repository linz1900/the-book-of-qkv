import math
import torch
import torch.nn.functional as F


def totals(logits, labels):
    if logits.shape[:2] != labels.shape:
        raise ValueError("supply unshifted labels")
    targets = labels[:, 1:]
    count = int((targets != -100).sum())
    if count == 0:
        return 0.0, 0
    scores = logits[:, :-1].double().transpose(1, 2)
    nll = F.cross_entropy(scores, targets, reduction="sum", ignore_index=-100)
    return nll.item(), count


def perplexity(batches):
    loss, count = 0.0, 0
    for logits, labels in batches:
        nll, n = totals(logits, labels)
        loss += nll
        count += n
    if not count:
        raise ValueError("no valid targets")
    return math.exp(loss / count)
