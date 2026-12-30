import torch


def two_rounds():
    rng = torch.Generator().manual_seed(81)
    actor = torch.zeros(2, requires_grad=True)
    ref = actor.detach().clone()
    history = []
    for _ in range(2):
        old = actor.detach().clone()
        idx = torch.multinomial(old.softmax(0), 1, generator=rng).item()
        log_old = old.log_softmax(0)[idx]
        log_ref = ref.log_softmax(0)[idx]
        advantage = (1.0 if idx == 0 else -1.0) - 0.1 * (log_old - log_ref)
        ratio = (actor.log_softmax(0)[idx] - log_old).exp()
        loss = -torch.minimum(
            ratio * advantage, ratio.clamp(0.8, 1.2) * advantage
        )
        (g,) = torch.autograd.grad(loss, actor)
        with torch.no_grad():
            actor.sub_(0.4 * g)
        history.append((idx, old, ref.clone(), actor.detach().clone()))
    return history
