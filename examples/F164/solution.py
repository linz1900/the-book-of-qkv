import torch


def ppo_round(seed=9):
    rng = torch.Generator().manual_seed(seed)
    actor = torch.zeros(2, requires_grad=True)
    value = torch.tensor(0.5, requires_grad=True)
    old = actor.detach().log_softmax(0)
    ref = torch.tensor([0.4, 0.6]).log()
    actions = torch.multinomial(
        old.exp(), 64, replacement=True, generator=rng
    )
    raw = torch.tensor([1.0, 0.0])[actions]
    target = raw - 0.1 * (old - ref)[actions]
    adv = target - value.detach()
    metrics = {
        "raw": raw.mean().item(),
        "target": target.mean().item(),
        "kl_ref": (old.exp() @ (old - ref)).item(),
        "passes": [],
    }
    for _ in range(2):
        log_r = (actor.log_softmax(0) - old)[actions]
        ratio = log_r.exp()
        direct = ratio * adv
        clipped = ratio.clamp(0.8, 1.2) * adv
        loss = -torch.minimum(direct, clipped).mean()
        metrics["passes"].append(
            dict(
                approx_kl=(ratio - 1 - log_r).mean().item(),
                clipfrac=(clipped < direct).float().mean().item(),
                max_move=(ratio - 1).abs().max().item(),
            )
        )
        (g,) = torch.autograd.grad(loss, actor)
        with torch.no_grad():
            actor.sub_(g)
    value_loss = (value - target).square().mean()
    (dv,) = torch.autograd.grad(value_loss, value)
    with torch.no_grad():
        value.sub_(0.5 * dv)
    metrics.update(p_first=actor.softmax(0)[0].item(), value=value.item())
    return metrics
