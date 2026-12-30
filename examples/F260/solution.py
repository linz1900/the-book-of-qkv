from concurrent.futures import ThreadPoolExecutor
from time import perf_counter_ns
from math import ceil

# A tiny bigram model, with greedy argmax at each step.
WEIGHTS = [[(17 * i + 11 * j) % 37 for j in range(32)] for i in range(32)]


def serve(request):
    last, limit = request
    tokens = []
    for _ in range(limit):
        last = max(range(32), key=WEIGHTS[last].__getitem__)
        tokens.append(last)
    return tokens


def timed(request):
    start = perf_counter_ns()
    tokens = serve(request)
    return tokens, perf_counter_ns() - start


def summary(rows, elapsed_ns):
    if not rows or elapsed_ns <= 0:
        raise ValueError("empty measurement")
    counts = sum(len(output) for output, _ in rows)
    delays = sorted(t for _, t in rows)
    p95 = delays[ceil(0.95 * len(delays)) - 1]
    return counts * 1e9 / elapsed_ns, p95 / 1e6


def replay(requests, clients):
    with ThreadPoolExecutor(max_workers=clients) as workers:
        list(workers.map(timed, requests[:clients]))
        start = perf_counter_ns()
        rows = list(workers.map(timed, requests))
        elapsed = perf_counter_ns() - start
    return summary(rows, elapsed), [out for out, _ in rows]
