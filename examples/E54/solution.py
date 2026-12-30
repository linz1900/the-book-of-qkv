"""E54 · 把半个累积窗口也存下来。Resume mid-accumulation.
An ordered CPU tensor dataset and deterministic torch model are assumed.
"""
from copy import deepcopy
import torch
from torch import nn


class Loop:
    def __init__(self, model, k, lr=.1):
        if type(k) is not int or k < 1:
            raise ValueError("positive accumulation count required")
        self.model, self.k = model, k
        self.opt = torch.optim.SGD(model.parameters(),lr=lr,momentum=.5)
        self.opt.zero_grad(set_to_none=True)
        self.cursor = self.pending = self.items = self.step = 0
        self.log = []

    def commit(self):
        if not self.pending:
            return
        for p in self.model.parameters():
            if p.grad is not None:
                p.grad.div_(self.items)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.step += 1
        self.log.append((self.step,self.cursor,self.items))
        self.pending = self.items = 0

    def run(self, batches, stop=None):
        end = len(batches) if stop is None else stop
        if (type(end) is not int or type(self.cursor) is not int
                or not 0 <= self.cursor <= end <= len(batches)):
            raise ValueError("invalid stop or cursor")
        self.model.train()
        while self.cursor < end:
            x,y = batches[self.cursor]
            pred = self.model(x)
            if pred.shape != y.shape or not y.numel():
                raise ValueError("bad target")
            # 先求和，提交时再除。Unequal microbatches get correct weight.
            (pred-y).square().sum().backward()
            self.pending += 1
            self.items += y.numel()
            self.cursor += 1
            if self.pending == self.k:
                self.commit()
        if self.cursor == len(batches):
            self.commit()

    def save(self):
        return deepcopy(dict(k=self.k, model=self.model.state_dict(),
                             opt=self.opt.state_dict(), cursor=self.cursor,
                             pending=self.pending, items=self.items,
                             grads=[p.grad for p in self.model.parameters()],
                             log=self.log, step=self.step,
                             rng=torch.get_rng_state()))

    def load(self, state):
        s = deepcopy(state)
        params = list(self.model.parameters())
        grads = s["grads"]
        pending = s["pending"]
        fields = ("k", "pending", "cursor", "step", "items")
        if (any(type(s[name]) is not int or s[name]<0 for name in fields)
                or self.k != s["k"] or not 0 <= pending < self.k
                or len(grads) != len(params)
                or bool(pending) != any(g is not None for g in grads)
                or (s["items"] > 0) != bool(pending)
                or s["step"] != len(s["log"])
                or s["cursor"] != (s["log"][-1][1] if s["log"] else 0)+pending):
            raise ValueError("invalid accumulation checkpoint")
        for p,g in zip(params,grads):
            if g is not None and g.shape != p.shape:
                raise ValueError("bad gradient shape")
        self.model.load_state_dict(s["model"])
        self.opt.load_state_dict(s["opt"])
        for p,g in zip(params,grads):
            p.grad = g
        self.log,self.cursor,self.step = s["log"],s["cursor"],s["step"]
        self.pending,self.items = pending,s["items"]
        torch.set_rng_state(s["rng"])


if __name__ == "__main__":
    torch.manual_seed(7)
    base = nn.Linear(1,1)
    data = [(torch.ones(i%2+1,1), torch.full((i%2+1,1),i/10.))
            for i in range(9)]
    full = Loop(deepcopy(base),4)
    full.run(data)
    part = Loop(deepcopy(base),4)
    part.run(data,stop=6)
    saved = part.save()
    assert saved["pending"] == 2
    resumed = Loop(deepcopy(base),4)
    resumed.load(saved)
    resumed.run(data)
    assert resumed.log == full.log == [(1,4,6),(2,8,6),(3,9,1)]
    for a,b in zip(full.model.parameters(),resumed.model.parameters()):
        assert torch.equal(a,b)
        assert torch.equal(full.opt.state[a]["momentum_buffer"],
                           resumed.opt.state[b]["momentum_buffer"])
    saved["grads"] = [None,None]
    try:
        part.load(saved)
    except ValueError:
        pass
    else:
        raise AssertionError("missing gradient accepted")
    print(resumed.log)
