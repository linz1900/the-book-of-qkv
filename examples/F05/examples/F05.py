def loss(w):
    return (2*w - 5)**2 / 2

w = 1.0
g = 2 * (2*w - 5)
new = w - 0.1*g
assert abs(loss(new)-1.62) < 1e-10
print(loss(w), new, round(loss(new), 2))
