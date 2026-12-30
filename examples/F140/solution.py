import torch
from torch.nn.functional import logsigmoid


def trace(new):
    prompt = "A bag weighs 3 kg. Repeat its mass with units."
    human = ("3 kg", "3")  # chosen, rejected

    def feature(text):
        return float("kg" in text.split())

    w = torch.tensor(0.0, requires_grad=True)
    gap = w * (feature(human[0]) - feature(human[1]))
    (grad,) = torch.autograd.grad(-logsigmoid(gap), w)
    frozen = (w - grad).detach()
    reward = frozen * torch.tensor([feature(y) for y in new])

    actor = torch.zeros(len(new), requires_grad=True)
    before = actor.softmax(0)
    (ascent,) = torch.autograd.grad(before @ reward, actor)
    after = (actor.detach() + ascent).softmax(0)
    return dict(
        prompt=prompt,
        human=human,
        new=new,
        scores=reward.tolist(),
        before=before.tolist(),
        after=after.tolist(),
    )
