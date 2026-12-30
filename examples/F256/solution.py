from collections import deque


def schedule(jobs, continuous, slots=2, budget=2):
    capacity = min(slots, budget)
    if capacity < 1 or any(t < 0 or n < 1 for _, t, n in jobs):
        raise ValueError("invalid workload")
    if len({name for name, _, _ in jobs}) != len(jobs):
        raise ValueError("duplicate request ID")
    queue = deque(sorted(jobs, key=lambda r: r[1]))
    active, wait, trace = {}, {}, []
    tick = 0
    while queue or active:
        if not active:
            tick = max(tick, queue[0][1])
        if continuous or not active:
            while queue and len(active) < capacity and queue[0][1] <= tick:
                name, arrival, length = queue.popleft()
                wait[name] = tick - arrival
                active[name] = length
        trace.append((tick, tuple(active)))
        active = {k: n - 1 for k, n in active.items() if n > 1}
        tick += 1
    return wait, trace
