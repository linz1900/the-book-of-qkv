from copy import deepcopy
import math
import torch


def replay(scores, patience):
    if patience < 1:
        raise ValueError("patience must be positive")
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    best, snapshot, stale = math.inf, None, 0
    for step, val in enumerate(scores, 1):
        if not math.isfinite(val):
            raise ValueError("nonfinite validation loss")
        with torch.no_grad():
            model.weight.add_(1.0)
        if val < best:
            best, best_step, stale = val, step, 0
            snapshot = deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= patience:
                break
    if snapshot is None:
        raise ValueError("no validation results")
    last = model.weight.item()
    model.load_state_dict(snapshot)
    model.eval()
    return step, best_step, last, model.weight.item()
