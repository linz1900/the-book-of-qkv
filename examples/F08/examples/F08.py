def loss(w):
    p = 2*max(0, 3*w-1) + 1
    return (p-3)**2 / 2

h = 1e-5
g = (loss(1+h)-loss(1-h))/(2*h)
assert abs(g-12) < 1e-7
print(round(g, 5))
