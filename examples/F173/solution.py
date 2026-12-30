import re
import torch


def score(text, gold):
    m = re.fullmatch(r"FINAL=([+-]?[0-9]{1,12})", text.strip())
    return int(m is not None), int(m is not None and int(m[1]) == gold)


def train_group_batch(strings, actions, gold):
    # [prompts, samples] stores actions drawn under a uniform old policy.
    if (
        actions.ndim != 2
        or len(gold) != actions.size(0)
        or actions.size(1) < 2
        or not actions.numel()
    ):
        raise ValueError("bad group layout")
    if ((actions < 0) | (actions >= len(strings))).any():
        raise ValueError("invalid action ID")
    grades = torch.tensor(
        [
            [score(strings[j], y) for j in row]
            for row, y in zip(actions.tolist(), gold)
        ]
    )
    format_ok, reward = grades.float().unbind(-1)
    sd = reward.std(1, correction=0, keepdim=True)
    adv = (reward - reward.mean(1, keepdim=True)) / (sd + 1e-6)
    z = torch.zeros(len(gold), len(strings), requires_grad=True)
    old = z.detach().log_softmax(1).gather(1, actions)
    current = z.log_softmax(1).gather(1, actions)
    ratio = (current - old).exp()
    gain = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
    (grad,) = torch.autograd.grad(-gain.mean(), z)
    post = (z.detach() - grad).softmax(1)
    return format_ok, reward, int((sd > 0).sum()), post
