"""按训练步换权重的多源混合器。Step-based curriculum over finite sources."""
from __future__ import annotations
from random import Random
from typing import Any
from bisect import bisect_right
from math import isfinite


class Mixer:
    """Weights are nonnegative integers. Exhausted sources are removed.

    同一步内若所有正权重来源都已耗尽，就停止，避免无限重试。
    Stop if every currently eligible source is exhausted.
    """
    def __init__(self, sources: dict[str, list[Any]], schedule: dict[int, dict[str, int]],
                 seed: int = 0):
        if (not isinstance(sources,dict) or not sources or
            any(not isinstance(k,str) or not isinstance(v,list) for k,v in sources.items())
            or not isinstance(schedule,dict) or 0 not in schedule or
            any(type(k) is not int or not isinstance(v,dict) for k,v in schedule.items())):
            raise ValueError("need sources and a schedule beginning at step zero")
        self.names = tuple(sorted(sources))
        self.data = {name: tuple(sources[name]) for name in self.names}
        self.milestones = sorted(schedule)
        self.weights = {}
        for step, weights in schedule.items():
            if type(step) is not int or step < 0 or set(weights) != set(self.names):
                raise ValueError("invalid milestone or source list")
            if any(type(w) is not int or w < 0 for w in weights.values()) or not sum(weights.values()):
                raise ValueError("each stage needs positive total weight")
            self.weights[step] = dict(weights)
        self.rng = Random(seed)
        self.step = 0
        self.cursor = dict.fromkeys(self.names, 0)

    def draw(self, u: float | None = None) -> tuple[str, Any]:
        stage = self.milestones[bisect_right(self.milestones, self.step)-1]
        available = [(k, self.weights[stage][k]) for k in self.names
                     if self.cursor[k] < len(self.data[k])]
        total = sum(w for _, w in available)
        if not total:
            raise StopIteration("no active source at this step")
        if u is None:
            draw = self.rng.randrange(total)
        else:
            if type(u) not in (float,int) or not 0 <= u < 1:
                raise ValueError("draw must be in [0,1)")
            a, b = u.as_integer_ratio()
            draw = a * total // b
        for name, weight in available:
            if draw < weight:
                pos = self.cursor[name]
                self.cursor[name] += 1
                self.step += 1
                return name, self.data[name][pos]
            draw -= weight
        raise AssertionError("invalid weight intervals")

    def snapshot(self) -> tuple:
        return self.step, self.cursor.copy(), self.rng.getstate()

    def restore(self, state: tuple) -> None:
        # 数据和课程计划须与保存时一致。Use the exact original sources and schedule.
        step, cursor, random_state = state
        if type(step) is not int or set(cursor) != set(self.names) or any(
            type(v) is not int or not 0 <= v <= len(self.data[k]) for k,v in cursor.items()
        ) or step != sum(cursor.values()):
            raise ValueError("inconsistent checkpoint")
        self.rng.setstate(random_state)
        self.step, self.cursor = step, cursor.copy()


if __name__ == "__main__":
    data = {k: list(range(25)) for k in ("web", "image", "video")}
    plan = {0: {"image":3, "video":1, "web":0}, 10: {"image":1, "video":3, "web":0},
            15: {"image":0, "video":0, "web":1}}
    m = Mixer(data, plan, seed=12)
    assert [m.draw(u)[0] for u in (.1,.8,.74,.75)] == ["image","video","image","video"]
    for _ in range(6):
        assert m.draw(.5)[0] == "image"
    saved = m.snapshot()
    expected = [m.draw(.5)] + [m.draw() for _ in range(8)]
    m.restore(saved)
    assert [m.draw(.5)] + [m.draw() for _ in range(8)] == expected
    assert expected[0][0] == "video" and expected[-1][0] == "web"
    try:
        Mixer({"a":[1]}, {0:{"a":0}})
    except ValueError:
        pass
    else:
        raise AssertionError("zero total weight")
    tiny = Mixer({"a":[], "b":[7]}, {0:{"a":99,"b":1}})
    assert tiny.draw() == ("b",7)
    try:
        tiny.draw()
    except StopIteration:
        print("resume and exhaustion OK")
    else:
        raise AssertionError("empty sources must stop")
