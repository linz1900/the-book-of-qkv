"""E56 · 在更新边界冻结训练状态。One coherent snapshot per update.
This example uses scalar SGD with momentum and a random data augmentation.
"""
from copy import deepcopy
from math import isfinite
from random import Random
from threading import RLock
import json


PARTS = {"model","optimizer","dataloader","rng"}


class Trainer:
    def __init__(self, data, seed=42):
        self.data = tuple(float(x) for x in data)
        if not self.data or not all(map(isfinite,self.data)):
            raise ValueError("need finite training rows")
        self.step = self.cursor = 0
        self.weight,self.momentum = 1.,0.
        self.rng = Random(seed)
        self.lock = RLock()

    def update(self):
        with self.lock:
            # 先准备候选值。Commit the RNG only with a finite update.
            rng = deepcopy(self.rng)
            target = self.data[self.cursor % len(self.data)] + rng.uniform(-.1,.1)
            m = .9*self.momentum + self.weight-target
            w = self.weight - .02*m
            if not isfinite(w):
                raise OverflowError("invalid weight")
            self.weight,self.momentum,self.rng = w,m,rng
            self.cursor += 1
            self.step += 1

    def snapshot(self):
        with self.lock:
            parts = {"model":self.weight, "optimizer":self.momentum,
                     "dataloader":{"cursor":self.cursor,"data":self.data},
                     "rng":self.rng.getstate()}
            records = [{"name":name,"step":self.step,"value":value}
                       for name,value in parts.items()]
            return json.dumps({"version":1,"step":self.step,"parts":records},
                              allow_nan=False)

    def restore(self, raw):
        s = json.loads(raw)
        t, records = s["step"],s["parts"]
        if type(s["version"]) is not int or s["version"] != 1 or type(t) is not int or t < 0:
            raise ValueError("bad snapshot header")
        if len(records) != len(PARTS) or {r["name"] for r in records} != PARTS:
            raise ValueError("duplicate or missing component")
        if any(type(r["step"]) is not int or r["step"] != t for r in records):
            raise ValueError("mixed update boundaries")
        values = {r["name"]:r["value"] for r in records}
        loader = values["dataloader"]
        if (type(loader["cursor"]) is not int or loader["cursor"] != t
                or tuple(loader["data"]) != self.data):
            raise ValueError("data position or dataset changed")
        w,m = values["model"],values["optimizer"]
        if not isfinite(w) or not isfinite(m):
            raise ValueError("nonfinite state")
        rng = Random()
        version,vector,spare = values["rng"]
        rng.setstate((version,tuple(vector),spare))
        # 先校验全部，再替换。No partial restore if a component fails.
        with self.lock:
            self.weight,self.momentum,self.rng = w,m,rng
            self.step,self.cursor = t,loader["cursor"]


if __name__ == "__main__":
    data = [1.,2.,5.]
    live = Trainer(data)
    for _ in range(8):
        live.update()
    saved = live.snapshot()
    restored = Trainer(data,seed=123)
    restored.restore(saved)
    for _ in range(5):
        live.update()
        restored.update()
        assert live.snapshot() == restored.snapshot()
    before = live.snapshot()
    for bad in ("stale","empty","duplicate","version"):
        x = json.loads(saved)
        if bad == "stale":
            x["parts"][1]["step"] -= 1
        elif bad == "empty":
            x["parts"] = []
        elif bad == "duplicate":
            x["parts"][3] = x["parts"][0]
        else:
            x["version"] += 1
        try:
            live.restore(json.dumps(x))
        except ValueError:
            assert live.snapshot() == before
        else:
            raise AssertionError("invalid checkpoint accepted")
    print(live.step,round(live.weight,8))
