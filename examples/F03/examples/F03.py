x = [[2, 3], [1, 0]]
w, b = [[4, 1], [2, 2]], [2, 0]
y = []
for row in x:
    assert len(row) == 2
    out = []
    for j, weights in enumerate(w):
        out.append(sum(a*c for a, c in zip(row, weights)) + b[j])
    y.append(out)
assert y == [[13, 10], [6, 2]]
print(y)
