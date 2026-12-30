import numpy as np


def reference(steps, state):
    ys = []
    for a, b, c in steps:
        state = a * state + b
        ys.append(c * state)
    return np.array(ys), state


def chunked(steps, size, state, reset_at=None):
    if size < 1:
        raise ValueError("invalid chunk size")
    out, ends = [], []
    for start in range(0, len(steps), size):
        if start == reset_at:  # deliberate fault for testing
            state = 0.0
        incoming = state
        local, gain = 0.0, 1.0
        for a, b, c in steps[start : start + size]:
            gain *= a
            local = a * local + b
            state = gain * incoming + local
            out.append(c * state)
        ends.append(state)
    return np.array(out), state, ends
