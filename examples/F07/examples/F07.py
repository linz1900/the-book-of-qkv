x, v = [3, 1], [2, -1]
z = [x[0]-x[1], x[1]-x[0]]
h = [max(0, t) for t in z]
p = sum(a*b for a, b in zip(h, v)) + 1
dp = p - 3
dv = [dp*a for a in h]
dz = [dp*b*(a > 0) for a, b in zip(z, v)]
dw = [[g*a for a in x] for g in dz]
assert dw == [[12, 4], [0, 0]]
print(dv, dp, dz, dw)
