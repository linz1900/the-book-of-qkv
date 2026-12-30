"""Q50 · 按步号重排、按进程去重。Late and duplicate rank reports.
A finite run has one synchronized interval per step. Each rank sends one row.
"""
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite, fsum
from fractions import Fraction


def _total(values):
    values = list(values)
    try:
        return fsum(values)
    except OverflowError:
        return sum(map(Fraction, values))


def _ratio(a, b):
    if not b:
        return None
    if isinstance(a, Fraction) or isinstance(b, Fraction):
        return float(Fraction(a) / Fraction(b))
    return a / b


@dataclass(frozen=True)
class Report:
    step: int
    rank: int
    tokens: int
    seconds: float
    loss_sum: float
    correct: int
    count: int


class Metrics:
    def __init__(self, world, window):
        if type(world) is not int or type(window) is not int or min(world,window) < 1:
            raise ValueError("positive world and window required")
        self.world,self.window = world,window
        self.rows = defaultdict(dict)

    def add(self, r):
        if (any(type(n) is not int for n in
                (r.step,r.rank,r.tokens,r.correct,r.count))
                or r.step < 0 or not 0 <= r.rank < self.world
                or r.tokens < 0 or not 0 <= r.correct <= r.count
                or not 0 < r.seconds < float("inf") or not isfinite(r.loss_sum)
                or (r.tokens == 0 and r.loss_sum != 0)):
            raise ValueError("invalid rank report")
        ranks = self.rows[r.step]
        if r.rank in ranks:
            if ranks[r.rank] != r:
                raise ValueError("conflicting duplicate")
            return False
        ranks[r.rank] = r
        return True

    def snapshot(self):
        complete = sorted(n for n,rs in self.rows.items() if len(rs) == self.world)
        steps = complete[-self.window:]
        items = [self.rows[n][r] for n in steps for r in range(self.world)]
        tokens = sum(x.tokens for x in items)
        count = sum(x.count for x in items)
        # 同一步各卡并行。The slowest rank determines the step time.
        seconds = _total(max(x.seconds for x in self.rows[n].values())
                       for n in steps)
        return dict(steps=steps,tokens=tokens,
                    loss=_ratio(_total(x.loss_sum for x in items), tokens),
                    tokens_per_s=_ratio(tokens, seconds),
                    accuracy=sum(x.correct for x in items)/count if count else None,
                    waiting=sorted(n for n in self.rows if len(self.rows[n])<self.world))


if __name__ == "__main__":
    m = Metrics(world=2,window=2)
    assert m.snapshot()["loss"] is None
    for step in (3,1,2,2):
        t = 10*step
        m.add(Report(step,0,t,1.,t*step,1,1))
        m.add(Report(step,1,0,.5,0.,0,0))
    m.add(Report(4,0,10,.5,10.,1,1))
    result = m.snapshot()
    assert result["steps"] == [2,3] and result["waiting"] == [4]
    assert result["tokens_per_s"] == 25 and result["loss"] == 2.6
    assert result["accuracy"] == 1.
    m.add(Report(4,1,0,1.,0.,3,9))
    assert m.snapshot()["steps"] == [3,4]
    assert m.snapshot()["accuracy"] == 5/11
    try:
        m.add(Report(4,0,11,.5,10.,1,1))
    except ValueError:
        pass
    else:
        raise AssertionError("conflict ignored")
    empty = Metrics(1,1)
    empty.add(Report(1,0,0,1.,0.,0,0))
    assert empty.snapshot()["accuracy"] is None
    print(result)
