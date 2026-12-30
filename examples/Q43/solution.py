"""Q43 · 溢出时整次更新都跳过。AMP with dynamic loss scaling.
PyTorch CPU bfloat16 by default. A CUDA model selects float16.
"""
import math
import torch
from torch import nn


def train(model, batches, optimizer, scaler, *, max_norm=1., inject=None):
    """inject maps step indices to exceptional gradient values for testing."""
    if not 0 < max_norm < math.inf:
        raise ValueError("invalid clipping threshold")
    params = [p for group in optimizer.param_groups for p in group["params"]
              if p.requires_grad]
    if not params or not scaler.is_enabled():
        raise ValueError("expected trainable parameters and an active scaler")
    device = params[0].device
    dtype = torch.bfloat16 if device.type == "cpu" else torch.float16
    history = []
    model.train()
    for i, (x, y) in enumerate(batches):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type,dtype=dtype):
            pred = model(x.to(device))
            if pred.shape != y.shape or y.numel() == 0:
                raise ValueError("need nonempty, matching targets")
            loss = nn.functional.mse_loss(pred.float(),y.to(device).float())
        previous = scaler.get_scale()
        scaler.scale(loss).backward()
        grads = [p.grad for p in params if p.grad is not None]
        if not grads:
            raise RuntimeError("no gradients")
        if inject and i in inject:
            grads[-1].fill_(inject[i])
        # 先还原再裁剪。GradScaler records inf and NaN during unscale.
        scaler.unscale_(optimizer)
        bad = not all(torch.isfinite(g).all().item() for g in grads)
        if not bad and torch.isfinite(loss).item():
            # Accumulate squared norms in double for the small dense model.
            norm = math.sqrt(sum(g.double().square().sum().item() for g in grads))
            factor = max_norm / max(max_norm,norm)
            for g in grads:
                g.mul_(factor)
            scaler.step(optimizer)
            scaler.update()
            committed = True
        else:
            # Never call the optimizer on a rejected step. Rejection also
            # interrupts the streak of successful updates, including when
            # only the scalar loss is nonfinite and gradients look finite.
            scaler.update(new_scale=previous*scaler.get_backoff_factor())
            state = scaler.state_dict()
            state["_growth_tracker"] = 0
            scaler.load_state_dict(state)
            committed = False
        history.append((i,committed,previous,scaler.get_scale()))
        optimizer.zero_grad(set_to_none=True)
    return history


if __name__ == "__main__":
    torch.manual_seed(42)
    model = nn.Linear(2,1)
    opt = torch.optim.SGD(model.parameters(),lr=.1,momentum=.9)
    scaler = torch.amp.GradScaler("cpu",init_scale=8.,growth_interval=100)
    batch = (torch.tensor([[2.,1.],[1.,3.]]),torch.tensor([[6.],[8.]]))
    before = torch.cat([p.detach().flatten() for p in model.parameters()])
    assert train(model,[batch],opt,scaler)[0][1]
    after = torch.cat([p.detach().flatten() for p in model.parameters()])
    assert 0 < (after-before).norm() <= .100001
    saved = [(p.detach().clone(),opt.state[p]["momentum_buffer"].clone())
             for p in model.parameters()]
    log = train(model,[batch,batch],opt,scaler,
                inject={0:float("inf"),1:float("nan")})
    assert log == [(0,False,8.,4.),(1,False,4.,2.)]
    for p,(w,m) in zip(model.parameters(),saved):
        assert torch.equal(p,w) and torch.equal(opt.state[p]["momentum_buffer"],m)
    assert train(model,[batch],opt,scaler)[0][1]
    print(log)
