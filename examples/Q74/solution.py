"""混精诊断。CPU autocast, scaled backward, FP32 SGD and first-failure diagnostics."""
from __future__ import annotations
from math import isfinite
import torch
from torch import nn, Tensor

HALF_MAX = torch.finfo(torch.float16).max


def stats(t: Tensor) -> dict:
    """只在有限元素上统计。Never let one NaN obscure the whole range."""
    flat = t.detach().double().flatten()
    values = flat[torch.isfinite(flat)]
    result = {"count": flat.numel(), "bad": flat.numel()-values.numel()}
    if values.numel():
        result.update(min=values.min().item(), max=values.max().item(),
                      mean=values.mean().item())
    return result


class GuardedSGD:
    """Train a CPU tensor-to-tensor model with FP32 parameters and no mutable buffers.
    教学用缩放策略。失败则减半至下限，成功时维持原倍数。参数全部检查后才写入。
    """
    def __init__(self, model: nn.Module, lr: float, scale: float = 128.):
        if not (0 < lr <= torch.finfo(torch.float32).max and 0 < scale <= 2**32):
            raise ValueError("invalid positive learning rate or scale")
        self.params = [(k,p) for k,p in model.named_parameters() if p.requires_grad]
        if not self.params or any(p.dtype != torch.float32 or p.device.type != "cpu"
                                  for _,p in self.params):
            raise ValueError("need trainable FP32 CPU parameters")
        if list(model.buffers()):
            raise ValueError("this example does not roll back mutable buffers")
        self.model, self.lr, self.scale = model, lr, scale

    def step(self, x: Tensor, target: Tensor, objective) -> dict:
        if not x.numel() or not target.numel():
            raise ValueError("empty training batch")
        self.model.zero_grad(set_to_none=True)
        log = dict(scale=self.scale, activations={}, grad_norm=None, updated=False)

        def skip(stage):
            if stage.startswith("gradient/") or stage == "scaled_loss":
                self.scale = max(self.scale/2, min(self.scale, 2.**-24))
            self.model.zero_grad(set_to_none=True)
            log.update(failed=stage, next_scale=self.scale)
            return log

        for name, t in [("input", x), ("target", target), *((f"parameter/{name}",p) for name,p in self.params)]:
            if not torch.isfinite(t).all():
                return skip(name)
        failures = []

        def observer(name):
            def hook(module, inputs, output):
                row = stats(output)
                log["activations"].setdefault(name, []).append(row)
                if row["bad"]:
                    failures.append("activation/" + name)
            return hook

        handles = [m.register_forward_hook(observer(name or "output"))
                   for name,m in self.model.named_modules() if not list(m.children())]
        try:
            with torch.autocast("cpu", dtype=torch.float16):
                pred = self.model(x)
        finally:
            for handle in handles:
                handle.remove()
        if failures or not torch.isfinite(pred).all():
            return skip(failures[0] if failures else "output")
        loss = objective(pred.float(), target.float())
        if loss.ndim != 0:
            raise ValueError("use a scalar objective")
        log["loss"] = loss.detach().item()
        if not isfinite(log["loss"]):
            return skip("loss")
        scaled = loss * self.scale
        if not torch.isfinite(scaled):
            return skip("scaled_loss")
        if not scaled.requires_grad:
            return skip("unused/" + self.params[0][0])
        scaled.backward()
        updates = []
        norm2 = 0.
        for name,p in self.params:
            g = p.grad
            if g is None:
                return skip("unused/" + name)
            # 本课主动限制放大梯度的范围。This is stricter than checking only FP32 grads.
            if not torch.isfinite(g).all() or (g.abs() > HALF_MAX).any():
                log["bad_grad"] = stats(g)
                return skip("gradient/" + name)
            grad = g.detach().float() / self.scale
            if not torch.isfinite(grad).all():
                return skip("unscaled/" + name)
            norm2 += grad.double().square().sum().item()
            updates.append((name,p,p.detach() - self.lr*grad))
        log["grad_norm"] = norm2**.5
        for name,_,candidate in updates:
            if not torch.isfinite(candidate).all():
                return skip("update/" + name)
        with torch.no_grad():
            for _, p, value in updates:
                p.copy_(value)
        log.update(updated=True, next_scale=self.scale)
        return log


if __name__ == "__main__":
    def fresh():
        linear = nn.Linear(1,1,bias=False)
        nn.init.ones_(linear.weight)
        return GuardedSGD(linear, lr=1/1024)

    x = torch.ones(1,1)
    # At x=1, d(sum(output * target))/dw equals the target.
    def linear_loss(pred, target):
        return (pred * target).sum()

    guard = fresh()
    bad = guard.step(x, x*512, linear_loss)
    assert bad["failed"] == "gradient/weight" and guard.scale == 64
    assert guard.model.weight.item() == 1.
    good = guard.step(x, x*512, linear_loss)
    assert good["grad_norm"] == 512 and guard.model.weight.item() == .5
    assert not fresh().step(x, x*(-512), linear_loss)["updated"]
    assert fresh().step(x, x*(-511.75), linear_loss)["updated"]
    guard = fresh()
    # At prediction 1 this is finite but its derivative is undefined (0/0).
    diag = guard.step(x, x, lambda y,t: ((y-t).square().sqrt()).sum())
    assert diag["failed"].startswith("gradient/") and guard.scale == 64
    assert guard.step(x*1e6, x, linear_loss)["failed"].startswith("activation/")
    assert guard.step(x, x, lambda y,t: (y*float("nan")).sum())["failed"] == "loss"
    assert guard.model.weight.item() == 1.
    print(bad, good)
