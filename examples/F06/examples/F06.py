def forward(x):
    a, b = x
    z = [a-b, b-a]
    h = [max(0, v) for v in z]
    return z, h, 2*h[0]-h[1]+1

assert forward((3, 1)) == ([2, -2], [2, 0], 5)
assert forward((1, 3))[2] == -1
print(forward((3, 1)))
