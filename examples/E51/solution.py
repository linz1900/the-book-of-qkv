"""单机用线程定位 queue/barrier 死锁。Simulate ranks with bounded waits."""
from __future__ import annotations
from dataclasses import dataclass
from itertools import zip_longest
from queue import Queue, Empty
from threading import Barrier, BrokenBarrierError, Thread
from typing import Optional
from math import isfinite
from statistics import mean


@dataclass(frozen=True)
class Call:
    op: str
    shape: tuple[int, ...]
    dtype: str
    root: Optional[int] = None
    group: str = "train"


def first_mismatch(logs: dict[int, list[Call]]):
    """Each rank in one group logs its intent BEFORE entering a collective.
    同一组按调用序号比较，保留缺席的进程。rank 是字典键，不参与操作等价判断。
    """
    if not logs:
        raise ValueError("empty process group")
    for index, calls in enumerate(zip_longest(*logs.values())):
        if len(set(calls)) > 1:
            return index, dict(zip(logs, calls))
    return None


def train_step(inputs: list[float | None], *, timeout=1., reproduce=False):
    """One work queue per rank, one global decision. None marks a missing sample.
    缺数据时也发结束标志。所有进程先交换状态，再一致决定继续或跳过。
    """
    n = len(inputs)
    if n < 2 or not isfinite(timeout) or timeout <= 0:
        raise ValueError("at least two ranks, positive finite timeout")
    if any(x is not None and not isfinite(x) for x in inputs):
        raise ValueError("expected finite scalar payloads")
    queues = [Queue(maxsize=1) for _ in inputs]
    for q, value in zip(queues, inputs):
        if reproduce and value is None:
            # Broken fixture only. The rank receives neither work nor a sentinel.
            continue
        q.put_nowait(value)
    barrier = Barrier(n, timeout=timeout)
    trace = {rank:[] for rank in range(n)}
    slots, results = [None]*n, [None]*n

    def rank_step(rank):
        events = trace[rank]
        try:
            events.append("queue.get")
            slots[rank] = queues[rank].get(timeout=timeout)
            events.append("barrier.enter")
            barrier.wait()
            events.append("barrier.leave")
            if any(x is None for x in slots):
                events.append("skip_all")
                return
            # Read shared inputs as a stand-in for a reduction.
            results[rank] = float(mean(slots))
            events.append("reduce.done")
        except Empty:
            events.append("queue.timeout")
            barrier.abort()
        except BrokenBarrierError:
            events.append("barrier.aborted")
            barrier.abort()

    workers = [Thread(target=rank_step, args=(rank,), daemon=True) for rank in range(n)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(2*timeout+1)
        if worker.is_alive():
            barrier.abort()
            raise TimeoutError(trace)
    if any(events[-1] not in {"reduce.done","skip_all"} for events in trace.values()):
        raise TimeoutError(trace)
    return results, trace


if __name__ == "__main__":
    a = Call("reduce",(4,),"fp32",0)
    b = Call("broadcast",(4,),"fp32",0)
    left = [a,b,a]
    assert first_mismatch({0:left, 1:[a,a]})[0] == 1
    assert first_mismatch({0:left, 1:left[:-1]})[0] == 2
    assert first_mismatch({0:[b], 1:[Call("broadcast",(4,),"fp32",1)]})[0] == 0
    assert first_mismatch({0:left, 1:left.copy()}) is None
    try:
        train_step([2.,None], timeout=.1, reproduce=True)
    except TimeoutError as error:
        trace = error.args[0]
        assert trace[0][-1] == "barrier.aborted" and trace[1][-1] == "queue.timeout"
        print("bounded failure",trace)
    else:
        raise AssertionError("the broken schedule should fail")
    results, trace = train_step([2.,None])
    assert all(events[-1] == "skip_all" for events in trace.values())
    assert results == [None,None]
    assert train_step([2.,6.,4.])[0] == [4.,4.,4.]
    print("coordinated skip",trace)
