from time import perf_counter_ns


def intervals(start, arrivals):
    if not arrivals:
        return None, []
    stamps = [start, *arrivals]
    changes = [b - a for a, b in zip(stamps, stamps[1:])]
    if min(changes) < 0:
        raise ValueError("out-of-order events")
    return changes[0] / 1e6, [t / 1e6 for t in changes[1:]]


def measure(generate):
    received, times = [], []
    start = perf_counter_ns()
    for token in generate():
        times.append(perf_counter_ns())
        received.append(token)
    return received, intervals(start, times)


def stream():
    word = "red"
    transitions = {"red": "blue", "blue": "green", "green": "red"}
    for _ in range(3):
        word = transitions[word]
        yield word
