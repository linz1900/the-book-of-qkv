import json

rows = [(0,0,0), (0,1,1), (1,0,1), (1,1,0)]
initial = [.7, -.7, -.7, .7, -.1, -.1, .5, .5, 0.]

def step(w, i):
    x, y, t = rows[i % len(rows)]
    a, b, c, d, u, v, r, s, bias = w
    h = max(0., a*x + b*y + u)
    k = max(0., c*x + d*y + v)
    error = r*h + s*k + bias - t
    ga = error*r*(h > 0)
    gb = error*s*(k > 0)
    grad = [ga*x, ga*y, gb*x, gb*y, ga, gb,
            error*h, error*k, error]
    return [p - .05*g for p, g in zip(w, grad)]

def trace(w, start, stop):
    for i in range(start, stop):
        w = step(w, i)
        yield w

reference = list(trace(initial, 0, 1200))
trained = list(trace(initial, 0, 602))[-1]
saved = json.dumps(dict(next_row=602, weights=trained))
del trained

state = json.loads(saved)
i, w = state['next_row'], state['weights']
assert rows[i % 4] == (1, 0, 1)
restored = list(trace(w, i, 1200))
assert len(restored) == 598 and restored == reference[i:]
assert step(w, i+1) != reference[i]
print(len(restored), 'matching updates')
